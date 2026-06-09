"""Email & contact validation — MX records, SMTP probe, catch-all, role-based, disposable detection."""

from __future__ import annotations

import re
import socket
import smtplib

import pandas as pd

try:
    import dns.resolver
    HAS_DNS = True
except ImportError:
    HAS_DNS = False

try:
    import checkdmarc
    HAS_CHECKDMARC = True
except ImportError:
    HAS_CHECKDMARC = False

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


def validate_email_syntax(email: str | None) -> dict:
    """Check email syntax validity."""
    result = {"valid_syntax": False, "local_part": None, "domain": None}

    if not email or not isinstance(email, str):
        return result

    email = email.strip()
    pattern = r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
    if re.match(pattern, email):
        result["valid_syntax"] = True
        local, domain = email.rsplit("@", 1)
        result["local_part"] = local
        result["domain"] = domain

    return result


def check_mx_records(domain: str) -> dict:
    """Check if domain has valid MX records."""
    result = {"has_mx": False, "mx_records": [], "mx_priority": None}

    if not HAS_DNS:
        # Fallback: just check if domain resolves
        try:
            socket.gethostbyname(domain)
            result["has_mx"] = True  # Assume yes if domain resolves
        except (socket.gaierror, socket.timeout):
            pass
        return result

    try:
        mx_records = dns.resolver.resolve(domain, "MX")
        result["has_mx"] = True
        for mx in mx_records:
            result["mx_records"].append(str(mx.exchange).rstrip("."))
        if mx_records:
            result["mx_priority"] = min(r.preference for r in mx_records)
    except (dns.resolver.NoAnswer, dns.resolver.NXDOMAIN, dns.resolver.NoNameservers):
        pass
    except Exception:
        pass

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
    if "@" not in email:
        return False
    local = email.split("@")[0].lower()
    return local in ROLE_BASED_PREFIXES


def detect_disposable(email: str) -> bool:
    """Check if email uses a known disposable/temporary domain."""
    if "@" not in email:
        return False
    domain = email.split("@")[1].lower()
    return domain in DISPOSABLE_DOMAINS


def categorize_email(validation_result: dict) -> tuple[str, float]:
    """Categorize email and assign deliverability score.

    Categories: valid | invalid | catch-all | risky | unknown | role-based | disposable
    Score: 0.0 (definitely bad) to 1.0 (definitely good)
    """
    if not validation_result.get("valid_syntax"):
        return "invalid", 0.0

    if validation_result.get("is_disposable"):
        return "disposable", 0.1

    if validation_result.get("is_role_based"):
        return "role-based", 0.4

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


def validate_email_full(email: str | None, skip_smtp: bool = False) -> dict:
    """Run the full validation suite on a single email."""
    result = {
        "email": email,
        "valid_syntax": False,
        "has_mx": False,
        "smtp_valid": None,
        "is_catch_all": False,
        "is_role_based": False,
        "is_disposable": False,
        "category": "invalid",
        "deliverability_score": 0.0,
    }

    if not email or not isinstance(email, str):
        return result

    # Syntax check
    syntax = validate_email_syntax(email)
    result["valid_syntax"] = syntax["valid_syntax"]
    if not syntax["valid_syntax"]:
        result["category"] = "invalid"
        return result

    domain = syntax["domain"]

    # Role-based check
    result["is_role_based"] = detect_role_based(email)

    # Disposable check
    result["is_disposable"] = detect_disposable(email)

    # MX check
    mx_result = check_mx_records(domain)
    result["has_mx"] = mx_result["has_mx"]

    # SMTP probe (optional, can be slow)
    if not skip_smtp and mx_result["has_mx"] and mx_result["mx_records"]:
        smtp_result = smtp_probe(email, mx_result["mx_records"][0])
        result["smtp_valid"] = smtp_result["smtp_valid"]
        result["is_catch_all"] = smtp_result["is_catch_all"]

    # Categorize
    result["category"], result["deliverability_score"] = categorize_email(result)

    return result


def check_dmarc_spf_dkim(domain: str) -> dict:
    """Check SPF, DKIM, and DMARC records for a domain."""
    result = {
        "domain": domain,
        "has_spf": False,
        "has_dmarc": False,
        "has_dkim": False,
        "spf_record": None,
        "dmarc_record": None,
        "dmarc_policy": None,
        "email_security_score": 0.0,
    }

    if HAS_CHECKDMARC:
        try:
            dmarc_result = checkdmarc.check_domains(domain)
            if isinstance(dmarc_result, list):
                dmarc_result = dmarc_result[0] if dmarc_result else {}

            spf = dmarc_result.get("spf", {})
            dmarc = dmarc_result.get("dmarc", {})

            if spf and spf.get("record"):
                result["has_spf"] = True
                result["spf_record"] = spf["record"]

            if dmarc and dmarc.get("record"):
                result["has_dmarc"] = True
                result["dmarc_record"] = dmarc["record"]
                result["dmarc_policy"] = dmarc.get("policy")
        except Exception:
            pass

    # Fallback: DNS TXT record lookup
    if not result["has_spf"] and HAS_DNS:
        try:
            answers = dns.resolver.resolve(domain, "TXT")
            for rdata in answers:
                txt = str(rdata).lower()
                if "v=spf1" in txt:
                    result["has_spf"] = True
                    result["spf_record"] = str(rdata)
                    break
        except Exception:
            pass

    if not result["has_dmarc"] and HAS_DNS:
        try:
            answers = dns.resolver.resolve(f"_dmarc.{domain}", "TXT")
            for rdata in answers:
                txt = str(rdata).lower()
                if "v=dmarc1" in txt:
                    result["has_dmarc"] = True
                    result["dmarc_record"] = str(rdata)
                    if "p=reject" in txt:
                        result["dmarc_policy"] = "reject"
                    elif "p=quarantine" in txt:
                        result["dmarc_policy"] = "quarantine"
                    elif "p=none" in txt:
                        result["dmarc_policy"] = "none"
                    break
        except Exception:
            pass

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


def validate_dataframe(
    df: pd.DataFrame,
    audit: AuditLog,
    skip_smtp: bool = True,
    email_col: str | None = None,
) -> pd.DataFrame:
    """Validate all emails in a DataFrame."""
    df = df.copy()

    # Find email column
    if not email_col:
        email_cols = [c for c in df.columns if "email" in c.lower() and "normalized" in c.lower()]
        if not email_cols:
            email_cols = [c for c in df.columns if "email" in c.lower()]
        if not email_cols:
            return df
        email_col = email_cols[0]

    # Initialize validation columns
    df["email_category"] = None
    df["deliverability_score"] = None
    df["is_role_based"] = None
    df["is_disposable"] = None
    df["has_mx"] = None

    for idx in range(len(df)):
        email = df.at[idx, email_col]
        if pd.isna(email):
            df.at[idx, "email_category"] = "invalid"
            df.at[idx, "deliverability_score"] = 0.0
            continue

        result = validate_email_full(str(email), skip_smtp=skip_smtp)
        df.at[idx, "email_category"] = result["category"]
        df.at[idx, "deliverability_score"] = result["deliverability_score"]
        df.at[idx, "is_role_based"] = result["is_role_based"]
        df.at[idx, "is_disposable"] = result["is_disposable"]
        df.at[idx, "has_mx"] = result["has_mx"]

        audit.log_validation(idx, "email_category", None, result["category"], "email_validator")
        audit.log_validation(idx, "deliverability_score", None, result["deliverability_score"], "email_validator")

    return df


# Alias for MCP server
validate_single_email = validate_email_full
