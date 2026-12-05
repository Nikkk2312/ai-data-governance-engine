"""Email and contact validation: syntax, MX records, optional SMTP probe, role-based and disposable detection.

What each category means:

- valid: the mailbox answered an SMTP probe (only with SMTP probing switched on).
- unknown: the syntax is fine and the domain has a mail server, but the mailbox
  itself was not probed. Also used when DNS could not be reached, so a network
  problem is never reported as a bad address.
- invalid: bad syntax, or the domain exists nowhere / has no mail server.
- role-based: a shared mailbox such as info@ or sales@.
- disposable: a throwaway mailbox provider.
- catch-all: the server accepts every address, so the mailbox cannot be confirmed.
- missing: the record has no email address at all.

Each record also gets ``email_check_note``, a plain reason for its category.
"""

from __future__ import annotations

import re
import smtplib
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from engine import dnsutil
from engine.dnsutil import HAS_DNS

try:
    import checkdmarc
    HAS_CHECKDMARC = True
except ImportError:
    HAS_CHECKDMARC = False

from engine import columns as cols
from engine.audit import AuditLog


# Role-based email prefixes (not tied to a person)
ROLE_BASED_PREFIXES = {
    "info", "sales", "support", "admin", "contact", "help", "hello",
    "team", "office", "billing", "marketing", "hr", "jobs", "careers",
    "press", "media", "legal", "compliance", "privacy", "abuse",
    "postmaster", "webmaster", "noreply", "no-reply", "newsletter",
    "feedback", "enquiries", "inquiries", "reception",
}

# Known disposable email domains
DISPOSABLE_DOMAINS = {
    "tempmail.com", "throwaway.email", "guerrillamail.com", "mailinator.com",
    "10minutemail.com", "trashmail.com", "yopmail.com", "sharklasers.com",
    "guerrillamailblock.com", "grr.la", "dispostable.com", "maildrop.cc",
    "fakeinbox.com", "tempail.com", "tempr.email", "discard.email",
    "temp-mail.org", "emailondeck.com", "mohmal.com", "burnermail.io",
    "getnada.com", "tmpmail.net", "tmpmail.org", "mailnesia.com",
    "mintemail.com", "tmail.ws", "inboxkitten.com",
}

# Endings reserved for documentation and testing (RFC 2606, RFC 6761). They never
# resolve, so looking them up only wastes time.
RESERVED_TLDS = {"example", "test", "invalid", "localhost"}
RESERVED_DOMAINS = {"example.com", "example.net", "example.org"}

DNS_TIMEOUT_SECONDS = 3.0
DNS_BUDGET_SECONDS = 25.0
DNS_WORKERS = 8
_DKIM_SELECTORS = ("default", "google", "selector1", "selector2", "k1")

_mx_cache: dict[str, dict] = {}


def is_reserved_domain(domain: str) -> bool:
    """True for domains set aside for examples and tests, which can never receive mail."""
    domain = (domain or "").lower().strip(".")
    return domain in RESERVED_DOMAINS or domain.rsplit(".", 1)[-1] in RESERVED_TLDS \
        or any(domain.endswith("." + d) for d in RESERVED_DOMAINS)


def validate_email_syntax(email: str | None) -> dict:
    """Check email syntax validity."""
    result = {"valid_syntax": False, "local_part": None, "domain": None}

    if not email or not isinstance(email, str):
        return result

    email = email.strip()
    if cols.is_email_syntax(email):
        local, domain = email.rsplit("@", 1)
        result["valid_syntax"] = True
        result["local_part"] = local
        result["domain"] = domain

    return result


def _resolve(name: str, record_type: str):
    """Look a name up. Raises dnsutil.NoRecord or dnsutil.DNSUnavailable."""
    return dnsutil.resolve(name, record_type)


def check_mx_records(domain: str, use_cache: bool = True) -> dict:
    """Check if a domain has mail servers.

    ``status`` says what happened: "found", "none" (the domain does not exist or
    publishes no mail server), "reserved" (an example or test domain, not looked
    up) or "error" (DNS could not be reached, so nothing is known).
    """
    domain = (domain or "").strip().lower().strip(".")
    if use_cache and domain in _mx_cache:
        return dict(_mx_cache[domain])

    result = {"has_mx": False, "mx_records": [], "mx_priority": None, "status": "none"}

    if not domain:
        return result

    if is_reserved_domain(domain):
        result["status"] = "reserved"
        _mx_cache[domain] = dict(result)
        return result

    if not HAS_DNS:
        # Fallback: just check if domain resolves
        try:
            socket.gethostbyname(domain)
            result["has_mx"] = True  # Assume yes if domain resolves
            result["status"] = "found"
        except socket.gaierror as exc:
            result["status"] = "none" if exc.errno in (socket.EAI_NONAME, 11001) else "error"
        except OSError:
            result["status"] = "error"
        if result["status"] != "error":
            _mx_cache[domain] = dict(result)
        return result

    try:
        answers = _resolve(domain, "MX")
        hosts = [(r.preference, str(r.exchange).rstrip(".")) for r in answers]
        # A single MX pointing at "." means "this domain accepts no mail" (RFC 7505)
        real = [(pref, host) for pref, host in hosts if host]
        if real:
            real.sort()
            result["has_mx"] = True
            result["mx_records"] = [host for _, host in real]
            result["mx_priority"] = real[0][0]
            result["status"] = "found"
    except dnsutil.NoRecord:
        result["status"] = "none"
    except Exception:  # timeouts, no name servers, no network
        result["status"] = "error"

    if result["status"] != "error":
        _mx_cache[domain] = dict(result)
    return result


def smtp_probe(email: str, mx_host: str, timeout: int = 5) -> dict:
    """Probe SMTP server to check if mailbox exists (without sending)."""
    result = {"smtp_valid": None, "smtp_response": None, "is_catch_all": False}

    try:
        smtp = smtplib.SMTP(timeout=timeout)
        smtp.connect(mx_host, 25)
        smtp.helo("verify.local")
        smtp.mail("verify@verify.local")
        code, msg = smtp.rcpt(email)
        result["smtp_valid"] = code == 250
        result["smtp_response"] = f"{code} {msg.decode('utf-8', errors='ignore')}"

        # Catch-all detection: try a random address
        import random
        import string
        random_local = "".join(random.choices(string.ascii_lowercase, k=12))
        domain = email.split("@")[1]
        code2, _ = smtp.rcpt(f"{random_local}@{domain}")
        if code2 == 250:
            result["is_catch_all"] = True

        smtp.quit()
    except (smtplib.SMTPException, OSError, TimeoutError):
        result["smtp_valid"] = None  # Inconclusive

    return result


def detect_role_based(email: str) -> bool:
    """Check if email is role-based (info@, sales@, etc.)."""
    if not isinstance(email, str) or "@" not in email:
        return False
    local = email.split("@")[0].lower().strip()
    return local in ROLE_BASED_PREFIXES


def detect_disposable(email: str) -> bool:
    """Check if email uses a known disposable/temporary domain."""
    if not isinstance(email, str) or "@" not in email:
        return False
    domain = email.rsplit("@", 1)[1].lower().strip()
    return domain in DISPOSABLE_DOMAINS


def categorize_email(validation_result: dict) -> tuple[str, float]:
    """Categorize email and assign deliverability score.

    Categories: valid | invalid | catch-all | unknown | role-based | disposable
    Score: 0.0 (definitely bad) to 1.0 (definitely good)
    """
    if not validation_result.get("valid_syntax"):
        return "invalid", 0.0

    if validation_result.get("is_disposable"):
        return "disposable", 0.1

    if validation_result.get("is_role_based"):
        return "role-based", 0.4

    # DNS could not be reached, or the domain is a reserved example: nothing is known
    if validation_result.get("mx_status") in ("error", "reserved", "not_checked"):
        return "unknown", 0.5

    if not validation_result.get("has_mx"):
        return "invalid", 0.1

    smtp = validation_result.get("smtp_valid")
    if smtp is True:
        if validation_result.get("is_catch_all"):
            return "catch-all", 0.6
        return "valid", 0.95

    if smtp is False:
        return "invalid", 0.15

    # SMTP inconclusive but has MX
    if validation_result.get("is_catch_all"):
        return "catch-all", 0.5

    return "unknown", 0.5


def _note_for(result: dict) -> str:
    """Plain reason for a category."""
    if not result.get("valid_syntax"):
        return "not a valid email address"
    if result.get("is_disposable"):
        return "throwaway mailbox provider"
    if result.get("is_role_based"):
        return "shared role mailbox, not a person"
    status = result.get("mx_status")
    if status == "reserved":
        return "example or test domain, not looked up"
    if status == "error":
        return "DNS could not be reached, mail server not checked"
    if status == "not_checked":
        return "mail server not checked"
    if not result.get("has_mx"):
        return "domain has no mail server"
    if result.get("smtp_valid") is True:
        return "mailbox answered" if not result.get("is_catch_all") else "server accepts every address"
    if result.get("smtp_valid") is False:
        return "mail server rejected the mailbox"
    return "mail server found, mailbox not probed"


def validate_email_full(email: str | None, skip_smtp: bool = False, mx_result: dict | None = None) -> dict:
    """Run the full validation suite on a single email.

    ``mx_result`` lets a caller pass in a lookup it has already done for the domain.
    """
    result = {
        "email": email,
        "valid_syntax": False,
        "has_mx": False,
        "mx_status": None,
        "smtp_valid": None,
        "is_catch_all": False,
        "is_role_based": False,
        "is_disposable": False,
        "category": "invalid",
        "deliverability_score": 0.0,
        "note": "not a valid email address",
    }

    if not email or not isinstance(email, str) or not email.strip():
        result["category"] = "missing"
        result["note"] = "no email address"
        return result

    email = email.strip()

    # Syntax check
    syntax = validate_email_syntax(email)
    result["valid_syntax"] = syntax["valid_syntax"]
    if not syntax["valid_syntax"]:
        return result

    domain = syntax["domain"]

    # Role-based check
    result["is_role_based"] = detect_role_based(email)

    # Disposable check
    result["is_disposable"] = detect_disposable(email)

    # MX check
    if mx_result is None:
        mx_result = check_mx_records(domain)
    result["has_mx"] = bool(mx_result.get("has_mx"))
    result["mx_status"] = mx_result.get("status") or ("found" if result["has_mx"] else "none")

    # SMTP probe (optional, can be slow)
    if not skip_smtp and mx_result.get("has_mx") and mx_result.get("mx_records"):
        smtp_result = smtp_probe(email, mx_result["mx_records"][0])
        result["smtp_valid"] = smtp_result["smtp_valid"]
        result["is_catch_all"] = smtp_result["is_catch_all"]

    # Categorize
    result["category"], result["deliverability_score"] = categorize_email(result)
    result["note"] = _note_for(result)

    return result


def _txt_records(name: str) -> list[str] | None:
    """TXT records for a name. An empty list means there are none; None means DNS did not answer."""
    try:
        return [b"".join(r.strings).decode("utf-8", errors="ignore") for r in _resolve(name, "TXT")]
    except dnsutil.NoRecord:
        return []
    except Exception:
        return None


def check_dmarc_spf_dkim(domain: str) -> dict:
    """Check SPF, DKIM, and DMARC records for a domain.

    DKIM keys live under a selector the sender chooses, so there is no way to
    list them. A handful of common selectors is tried; ``has_dkim`` is True only
    when one of them answers, and ``dkim_note`` says what was tried.
    """
    domain = (domain or "").strip().lower()
    result = {
        "domain": domain,
        "has_spf": False,
        "has_dmarc": False,
        "has_dkim": False,
        "spf_record": None,
        "dmarc_record": None,
        "dmarc_policy": None,
        "dkim_selector": None,
        "dkim_note": "not checked",
        "checked": False,
        "email_security_score": 0.0,
    }

    if not domain or not HAS_DNS or is_reserved_domain(domain):
        result["dkim_note"] = "not checked: " + (
            "no domain" if not domain else "example or test domain" if HAS_DNS else "DNS library not installed")
        return result

    spf_records = _txt_records(domain)
    if spf_records is None:
        # DNS did not answer: say so instead of reporting "no SPF, no DMARC"
        result["dkim_note"] = "not checked: DNS could not be reached"
        return result

    result["checked"] = True

    for txt in spf_records:
        if txt.lower().startswith("v=spf1"):
            result["has_spf"] = True
            result["spf_record"] = txt
            break

    for txt in _txt_records(f"_dmarc.{domain}") or []:
        lower = txt.lower().replace(" ", "")
        if lower.startswith("v=dmarc1"):
            result["has_dmarc"] = True
            result["dmarc_record"] = txt
            match = re.search(r"(?:^|;)p=(reject|quarantine|none)", lower)
            result["dmarc_policy"] = match.group(1) if match else None
            break

    for selector in _DKIM_SELECTORS:
        records = _txt_records(f"{selector}._domainkey.{domain}") or []
        if any("p=" in r.replace(" ", "").lower() for r in records):
            result["has_dkim"] = True
            result["dkim_selector"] = selector
            break
    result["dkim_note"] = (
        f"found with selector '{result['dkim_selector']}'" if result["has_dkim"]
        else "no key under the common selectors tried (" + ", ".join(_DKIM_SELECTORS) + "); the sender may use another"
    )

    # Score email security
    score = 0.0
    if result["has_spf"]:
        score += 0.35
    if result["has_dmarc"]:
        score += 0.35
        if result["dmarc_policy"] == "reject":
            score += 0.15
        elif result["dmarc_policy"] == "quarantine":
            score += 0.10
    if result["has_dkim"]:
        score += 0.15
    result["email_security_score"] = round(score, 2)

    return result


def lookup_domains(domains: list[str], budget_seconds: float = DNS_BUDGET_SECONDS) -> dict[str, dict]:
    """Look up mail servers for many domains at once, each domain only once.

    Stops early when DNS is clearly unreachable or the time budget runs out;
    domains that were not looked up come back with status "error" or
    "not_checked" so the caller can say so instead of guessing.
    """
    unique = sorted({d.strip().lower() for d in domains if isinstance(d, str) and d.strip()})
    results: dict[str, dict] = {}
    if not unique:
        return results

    def skipped(status: str) -> dict:
        return {"has_mx": False, "mx_records": [], "mx_priority": None, "status": status}

    # Probe first: if the first few real lookups all fail, DNS is unreachable
    to_check = [d for d in unique if not is_reserved_domain(d)]
    for domain in unique:
        if is_reserved_domain(domain):
            results[domain] = check_mx_records(domain)

    deadline = time.monotonic() + budget_seconds
    probe, rest = to_check[:3], to_check[3:]
    for domain in probe:
        results[domain] = check_mx_records(domain)
    if probe and all(results[d]["status"] == "error" for d in probe):
        for domain in rest:
            results[domain] = skipped("error")
        return results

    if rest:
        pool = ThreadPoolExecutor(max_workers=DNS_WORKERS)
        try:
            futures = {domain: pool.submit(check_mx_records, domain) for domain in rest}
            for domain, future in futures.items():
                remaining = deadline - time.monotonic()
                try:
                    results[domain] = future.result(timeout=max(remaining, 0.01))
                except Exception:
                    future.cancel()
                    results[domain] = skipped("not_checked")
        finally:
            # Do not wait for lookups that are past the time budget
            pool.shutdown(wait=False, cancel_futures=True)
    return results


def validate_dataframe(
    df: pd.DataFrame,
    audit: AuditLog,
    skip_smtp: bool = True,
    email_col: str | None = None,
) -> pd.DataFrame:
    """Validate all emails in a DataFrame.

    Adds ``email_category``, ``deliverability_score``, ``is_role_based``,
    ``is_disposable``, ``has_mx`` and ``email_check_note``. Each domain is looked
    up once. ``df.attrs["validation"]`` holds a short summary, including whether
    DNS could be reached.
    """
    df = df.copy()

    # Find email column
    if not email_col or email_col not in df.columns:
        email_col = cols.primary_email_column(df)
        if not email_col:
            df.attrs["validation"] = {"email_column": None, "dns": "not_needed",
                                      "note": "no email column found, nothing validated"}
            return df

    emails = df[email_col].map(lambda v: cols.text(v))
    syntax_ok = emails.map(lambda e: validate_email_syntax(e)["valid_syntax"])
    domains = [e.rsplit("@", 1)[1].lower() for e, ok in zip(emails, syntax_ok) if ok]
    mx_by_domain = lookup_domains(domains)

    categories, scores, role, disposable, has_mx, notes = [], [], [], [], [], []
    for email in emails:
        domain = email.rsplit("@", 1)[1].lower() if "@" in email else ""
        result = validate_email_full(email or None, skip_smtp=skip_smtp, mx_result=mx_by_domain.get(domain))
        categories.append(result["category"])
        scores.append(result["deliverability_score"])
        role.append(result["is_role_based"] if email else None)
        disposable.append(result["is_disposable"] if email else None)
        has_mx.append(result["has_mx"] if result["mx_status"] in ("found", "none") else None)
        notes.append(result["note"])

    df["email_category"] = pd.Series(categories, index=df.index, dtype=object)
    df["deliverability_score"] = pd.Series(scores, index=df.index, dtype=float)
    df["is_role_based"] = pd.Series(role, index=df.index, dtype=object)
    df["is_disposable"] = pd.Series(disposable, index=df.index, dtype=object)
    df["has_mx"] = pd.Series(has_mx, index=df.index, dtype=object)
    df["email_check_note"] = pd.Series(notes, index=df.index, dtype=object)

    for position, idx in enumerate(df.index):
        if emails.iloc[position]:
            audit.log_validation(idx, "email_category", None, categories[position], "email_validator")

    statuses = [r["status"] for r in mx_by_domain.values()]
    looked_up = [s for s in statuses if s != "reserved"]
    if not looked_up:
        dns_state = "not_needed"
    elif all(s == "error" for s in looked_up):
        dns_state = "unreachable"
    elif any(s in ("error", "not_checked") for s in looked_up):
        dns_state = "partial"
    else:
        dns_state = "ok"
    reserved = statuses.count("reserved")
    note = {
        "unreachable": "DNS could not be reached, so mail servers were not checked. Syntax, role and "
                       "disposable checks still ran. Affected addresses are marked unknown, not invalid.",
        "partial": "Some domains could not be looked up in time and are marked unknown.",
        "ok": f"Mail servers were looked up for {len(looked_up)} "
              f"{'domain' if len(looked_up) == 1 else 'domains'}.",
        "not_needed": "No domain needed a DNS lookup.",
    }[dns_state]
    if reserved:
        # Say why most of a sample or test list comes back "unknown"
        note += (f" {reserved} example or test {'domain is' if reserved == 1 else 'domains are'} never looked up "
                 "(.example, .test and the like), so their addresses are marked unknown, not valid or invalid.")
    df.attrs["validation"] = {
        "email_column": email_col,
        "domains_checked": len(looked_up),
        "domains_reserved": reserved,
        "dns": dns_state,
        "smtp_probe": not skip_smtp,
        "note": note,
    }
    return df


# Alias for MCP server
validate_single_email = validate_email_full
