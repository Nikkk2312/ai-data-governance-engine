"""Enrichment engine: multi-source waterfall with a verification step.

Free enrichment sources:
- DNS/domain liveness check
- Website parse (title, meta description, tech signatures)
- Tech-stack detection from HTML signatures
- Wikidata API for company firmographics (accepted only when the entity's
  official website is the record's domain)

What leaves the machine: the company domain goes to DNS and to the company's
own website, and the company name goes to Wikidata. No personal fields
(names, emails, phone numbers) are sent anywhere.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from urllib.parse import urlparse

import pandas as pd

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

try:
    from bs4 import BeautifulSoup
    HAS_BS4 = True
except ImportError:
    HAS_BS4 = False

from engine import dnsutil
from engine.dnsutil import HAS_DNS
from engine import columns as cols
from engine.audit import AuditLog
from engine.validate import is_reserved_domain


# Known tech signatures in HTML/headers (200+)
TECH_SIGNATURES = {
    # --- Analytics & Tracking ---
    "Google Analytics": ["google-analytics.com", "googletagmanager.com/gtag/js", "/ga.js"],
    "Google Tag Manager": ["googletagmanager.com", "gtm.js"],
    "Google Analytics 4": ["gtag('config', 'g-", "gtag(\"config\", \"g-", "gtag/js?id=g-"],
    "Adobe Analytics": ["omtrdc.net", "sc.omtrdc", "s_code.js", "appmeasurement"],
    "Mixpanel": ["mixpanel.com", "mixpanel.init"],
    "Amplitude": ["amplitude.com", "cdn.amplitude.com"],
    "Heap": ["heap-api.com", "heapanalytics.com"],
    "Segment": ["cdn.segment.com", "api.segment.io"],
    "Hotjar": ["hotjar.com", "static.hotjar.com"],
    "FullStory": ["fullstory.com/s/fs.js", "edge.fullstory.com"],
    "Mouseflow": ["mouseflow.com"],
    "Lucky Orange": ["luckyorange.com"],
    "Crazy Egg": ["crazyegg.com"],
    "Pendo": ["pendo.io", "cdn.pendo.io"],
    "Plausible": ["plausible.io"],
    "Matomo": ["matomo.js", "piwik.js"],
    "Clicky": ["clicky.com", "static.getclicky.com"],
    "Kissmetrics": ["kissmetrics.com"],
    "Snowplow": ["snowplowanalytics", "snowplow.io", "/sp.js"],
    "PostHog": ["posthog.com", "posthog.init"],
    "Rudderstack": ["rudderstack.com"],
    "LogRocket": ["logrocket.com", "lr-ingest"],
    # --- Advertising & Pixels ---
    "Facebook Pixel": ["connect.facebook.net", "fbevents.js", "fbq("],
    "LinkedIn Insight": ["snap.licdn.com", "linkedin.com/px"],
    "TikTok Pixel": ["analytics.tiktok.com"],
    "Twitter Pixel": ["static.ads-twitter.com", "twq("],
    "Pinterest Tag": ["pintrk(", "ct.pinterest.com"],
    "Snapchat Pixel": ["sc-static.net/scevent"],
    "Reddit Pixel": ["rdt('init'", "alb.reddit.com"],
    "Google Ads": ["googleads.g.doubleclick.net", "pagead/js"],
    "Bing Ads": ["bat.bing.com", "uetq"],
    "Criteo": ["criteo.com", "criteo.net"],
    "AdRoll": ["adroll.com"],
    "Taboola": ["taboola.com", "tblcdn.com"],
    "Outbrain": ["outbrain.com", "outbrainImg"],
    "Quora Pixel": ["quora.com/_/ad"],
    # --- Marketing Automation ---
    "HubSpot": ["js.hs-scripts.com", "hs-analytics", "hubspot"],
    "Marketo": ["marketo.com", "munchkin.js"],
    "Pardot": ["pardot.com", "pi.pardot.com"],
    "Salesforce": ["salesforce.com", "force.com"],
    "Mailchimp": ["mailchimp.com", "list-manage.com", "chimpstatic.com"],
    "ActiveCampaign": ["activecampaign.com", "trackcmp.net"],
    "Klaviyo": ["klaviyo.com", "static.klaviyo.com"],
    "Braze": ["braze.com", "sdk.iad-01.braze.com"],
    "Iterable": ["iterable.com"],
    "Customer.io": ["customer.io", "track.customer.io"],
    "Drip": ["getdrip.com"],
    "ConvertKit": ["convertkit.com"],
    "Autopilot": ["autopilothq.com"],
    "Eloqua": ["eloqua.com", "elqcfg"],
    "Act-On": ["acton.com"],
    "Keap": ["infusionsoft.com", "keap.com"],
    "Sendinblue": ["sendinblue.com", "sibautomation.com"],
    "Omnisend": ["omnisend.com", "omnisrc.com"],
    "Mailjet": ["mailjet.com"],
    # --- CRM & Sales ---
    "Salesforce CRM": ["salesforceiq.com", "lightning.force.com"],
    "HubSpot CRM": ["api.hubspot.com"],
    "Pipedrive": ["pipedrive.com"],
    "Zoho CRM": ["zoho.com", "zohocdn.com"],
    "Freshsales": ["freshsales.io"],
    "Close.com": ["close.com"],
    "Outreach": ["outreach.io"],
    "SalesLoft": ["salesloft.com"],
    "Gong": ["gong.io"],
    "Chorus": ["chorus.ai"],
    "Apollo.io": ["apollo.io"],
    "ZoomInfo": ["zoominfo.com", "ws.zoominfo.com"],
    "Lusha": ["lusha.com"],
    "Clearbit": ["clearbit.com", "reveal.clearbit.com"],
    "6sense": ["6sense.com", "j.6sc.co"],
    "Demandbase": ["demandbase.com", "tag.demandbase.com"],
    "Bombora": ["bombora.com"],
    "LeadFeeder": ["leadfeeder.com"],
    # --- Chat & Support ---
    "Intercom": ["intercom.io", "intercomcdn.com"],
    "Drift": ["drift.com", "driftt.com"],
    "Zendesk": ["zendesk.com", "zdassets.com"],
    "Freshdesk": ["freshdesk.com"],
    "LiveChat": ["livechat.com", "livechatinc.com"],
    "Crisp": ["crisp.chat"],
    "Tawk.to": ["tawk.to"],
    "Olark": ["olark.com"],
    "HelpScout": ["helpscout.net", "beacon-v2.helpscout.net"],
    "Tidio": ["tidio.co"],
    "Chatwoot": ["chatwoot.com"],
    "Front": ["frontapp.com"],
    "Kustomer": ["kustomer.com"],
    # --- CMS & E-Commerce ---
    "WordPress": ["wp-content", "wp-includes"],
    "Shopify": ["cdn.shopify.com", "myshopify.com"],
    "Wix": ["wix.com", "parastorage.com"],
    "Squarespace": ["squarespace.com", "sqsp.com"],
    "Webflow": ["webflow.com", "website-files.com"],
    "Drupal": ["drupal.js", "drupal.org"],
    "Joomla": ["joomla", "/media/jui"],
    "Magento": ["magento", "mage/cookies"],
    "WooCommerce": ["woocommerce", "wc-ajax"],
    "BigCommerce": ["bigcommerce.com"],
    "PrestaShop": ["prestashop"],
    "Ghost": ["ghost.org", "ghost.io"],
    "Contentful": ["contentful.com", "ctfassets.net"],
    "Sanity": ["sanity.io", "cdn.sanity.io"],
    "Strapi": ["strapi.io"],
    "HubSpot CMS": ["hs-sites.com", "hubspot.com/hubfs"],
    "Gatsby": ["gatsby", "gatsby-image"],
    # --- JavaScript Frameworks ---
    "React": ["react-dom", "data-reactroot", "react.production.min", "_next/static", "__next"],
    "Next.js": ["_next/static", "__NEXT_DATA__"],
    "Vue.js": ["vue.js", "vue.min.js", "vuejs"],
    "Nuxt.js": ["__nuxt", "/_nuxt/"],
    "Angular": ["ng-version", "angular.js", "angular.min.js"],
    "Svelte": ["svelte", "__svelte"],
    "jQuery": ["jquery.js", "jquery.min.js", "jquery-"],
    "Bootstrap": ["bootstrap.min.css", "bootstrap.min.js"],
    "Tailwind CSS": ["tailwindcss", "tailwind.min.css"],
    "Material UI": ["mui.com", "@mui"],
    "Ember.js": ["ember.js", "emberjs"],
    "Backbone.js": ["backbone.js"],
    "Alpine.js": ["alpinejs", "x-data"],
    "htmx": ["htmx.org", "hx-get", "hx-post"],
    "Stimulus": ["stimulus", "@hotwired"],
    "Turbo": ["@hotwired/turbo"],
    "Astro": ["astro.build"],
    "Remix": ["remix.run"],
    # --- Infrastructure & Hosting ---
    "Cloudflare": ["cloudflare", "cf-ray"],
    "AWS": ["amazonaws.com", "cloudfront.net", "awsstatic.com"],
    "AWS CloudFront": ["cloudfront.net"],
    "Google Cloud": ["storage.googleapis.com", "appspot.com", "run.app", "x-cloud-trace-context"],
    "Azure": ["azure.com", "azurewebsites.net", "azureedge.net"],
    "Vercel": ["vercel.app", "vercel.com"],
    "Netlify": ["netlify.app", "netlify.com"],
    "Heroku": ["herokuapp.com"],
    "DigitalOcean": ["digitaloceanspaces.com"],
    "Fastly": ["fastly.net", "fastly.com"],
    "Akamai": ["akamai.net", "akamaihd.net"],
    "Nginx": ["'server': 'nginx", "server: nginx"],
    "Apache": ["'server': 'apache", "server: apache"],
    "Docker": ["docker.com", "docker.io"],
    "Kubernetes": ["kubernetes.io", "k8s.io"],
    # --- Payments ---
    "Stripe": ["js.stripe.com", "stripe.com"],
    "PayPal": ["paypal.com", "paypalobjects.com"],
    "Braintree": ["braintreegateway.com", "braintree-api.com"],
    "Square": ["squareup.com", "square.com"],
    "Adyen": ["adyen.com"],
    "Chargebee": ["chargebee.com", "js.chargebee.com"],
    "Recurly": ["recurly.com", "js.recurly.com"],
    "Paddle": ["paddle.com", "cdn.paddle.com"],
    "Zuora": ["zuora.com"],
    # --- A/B Testing & Personalization ---
    "Optimizely": ["optimizely.com", "cdn.optimizely.com"],
    "VWO": ["visualwebsiteoptimizer.com", "dev.visualwebsiteoptimizer.com"],
    "Google Optimize": ["optimize.google.com"],
    "LaunchDarkly": ["launchdarkly.com"],
    "AB Tasty": ["abtasty.com"],
    "Kameleoon": ["kameleoon.com"],
    "Dynamic Yield": ["dynamicyield.com"],
    "Mutiny": ["mutinyhq.com"],
    # --- Security & Auth ---
    "reCAPTCHA": ["recaptcha", "google.com/recaptcha"],
    "hCaptcha": ["hcaptcha.com"],
    "Auth0": ["auth0.com", "cdn.auth0.com"],
    "Okta": ["okta.com"],
    "Firebase Auth": ["firebase.google.com", "firebaseapp.com"],
    "Cloudflare Turnstile": ["challenges.cloudflare.com"],
    # --- Video & Media ---
    "YouTube": ["youtube.com/embed", "youtube-nocookie.com"],
    "Vimeo": ["player.vimeo.com", "vimeocdn.com"],
    "Wistia": ["wistia.com", "wistia.net"],
    "Vidyard": ["vidyard.com", "play.vidyard.com"],
    "Loom": ["loom.com"],
    "Brightcove": ["brightcove.com", "brightcovecdn.com"],
    # --- Social & Reviews ---
    "Trustpilot": ["trustpilot.com", "widget.trustpilot.com"],
    "G2": ["g2.com", "g2crowd.com"],
    "Capterra": ["capterra.com"],
    "Yotpo": ["yotpo.com", "staticw2.yotpo.com"],
    # --- Scheduling & Forms ---
    "Calendly": ["calendly.com", "assets.calendly.com"],
    "Typeform": ["typeform.com"],
    "Formstack": ["formstack.com"],
    "JotForm": ["jotform.com"],
    "Chilipiper": ["chilipiper.com"],
    # --- Data & Tag Management ---
    "Google Data Studio": ["datastudio.google.com"],
    "Tealium": ["tealium.com", "tealiumiq.com"],
    "OneTrust": ["onetrust.com", "cookielaw.org"],
    "CookieBot": ["cookiebot.com"],
    "TrustArc": ["trustarc.com"],
    "Osano": ["osano.com"],
    # --- Communication ---
    "Twilio": ["twilio.com"],
    "SendGrid": ["sendgrid.com", "sendgrid.net"],
    "Slack": ["slack.com"],
    "Microsoft Teams": ["teams.microsoft.com"],
}


MAX_HTML_BYTES = 500_000
DNS_TIMEOUT_SECONDS = 3.0
DEFAULT_BUDGET_SECONDS = 45.0
ENRICHMENT_COLUMNS = ["domain_live", "http_status", "website_title", "website_description",
                      "tech_stack", "wikidata_id", "founded_year", "employee_count", "enrichment_note"]
_STATUS_COLUMNS = ("domain_live", "http_status", "enrichment_note")
_USER_AGENT = "ai-data-governance-engine/0.1 (open-source data quality tool)"


def _resolve_host(domain: str) -> tuple[str, list[str]]:
    """Resolve a host name. Returns (status, addresses); status is "ok", "nxdomain" or "error"."""
    try:
        return "ok", [str(ipaddress.ip_address(domain.strip("[]")))]  # already an address: nothing to look up
    except ValueError:
        pass
    if HAS_DNS:
        addresses: list[str] = []
        saw_error = False
        for record_type in ("A", "AAAA"):
            try:
                addresses.extend(str(r) for r in dnsutil.resolve(domain, record_type))
            except dnsutil.NoRecord:
                continue
            except Exception:
                saw_error = True
            if addresses:
                break
        if addresses:
            return "ok", addresses
        return ("error" if saw_error else "nxdomain"), []
    try:
        infos = socket.getaddrinfo(domain, None)
        return "ok", sorted({info[4][0] for info in infos})
    except socket.gaierror as exc:
        return ("nxdomain" if exc.errno in (socket.EAI_NONAME, 11001) else "error"), []
    except OSError:
        return "error", []


def _is_public_host(addresses: list[str]) -> bool:
    """True only when every address is a public internet address.

    The engine fetches whatever domain a list names, so it must refuse
    loopback, private and link-local addresses (the machine's own network).
    """
    if not addresses:
        return False
    for address in addresses:
        try:
            if not ipaddress.ip_address(address).is_global:
                return False
        except ValueError:
            return False
    return True


def _fetch_page(domain: str, timeout: float = 6.0) -> tuple[int | None, str, dict]:
    """Fetch a site's home page safely. Returns (status, html, headers); status None when it failed."""
    if not HAS_HTTPX:
        return None, "", {}
    for scheme in ("https", "http"):
        url = f"{scheme}://{domain}"
        try:
            for _ in range(4):  # follow at most three redirects, checking each hop
                host = urlparse(url).hostname or ""
                status, addresses = _resolve_host(host)
                if status != "ok" or not _is_public_host(addresses):
                    return None, "", {}
                with httpx.stream("GET", url, timeout=timeout, follow_redirects=False,
                                  headers={"User-Agent": _USER_AGENT}) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        url = str(resp.url.join(resp.headers["location"]))
                        if urlparse(url).scheme not in ("http", "https"):
                            return None, "", {}
                        continue
                    body = b""
                    for chunk in resp.iter_bytes():
                        body += chunk
                        if len(body) >= MAX_HTML_BYTES:
                            break
                    return resp.status_code, body.decode(resp.encoding or "utf-8", errors="replace"), dict(resp.headers)
        except Exception:
            continue
    return None, "", {}


def check_domain_liveness(domain: str) -> dict:
    """Check if a domain resolves and is live.

    ``status`` is "live", "no_dns" (the name does not exist), "private" (it
    points at a non-public address and was not fetched), "reserved" (an example
    or test domain) or "error" (DNS could not be reached, nothing is known).
    """
    domain = (domain or "").strip().lower()
    result = {"domain": domain, "dns_resolves": False, "http_status": None, "status": "no_dns"}
    if not domain:
        return result
    if is_reserved_domain(domain):
        result["status"] = "reserved"
        return result

    status, addresses = _resolve_host(domain)
    if status != "ok":
        result["status"] = "error" if status == "error" else "no_dns"
        return result
    result["dns_resolves"] = True
    if not _is_public_host(addresses):
        result["status"] = "private"
        return result

    result["status"] = "live"
    http_status, _, _ = _fetch_page(domain, timeout=5.0)
    result["http_status"] = http_status
    return result


def detect_tech_stack(html: str, headers: dict | None = None) -> list[str]:
    """Names of the tools whose signature appears in a page's HTML or response headers."""
    html_lower = (html or "").lower()
    header_str = str(headers or {}).lower()
    detected = []
    for tech, signatures in TECH_SIGNATURES.items():
        if any(sig.lower() in html_lower or sig.lower() in header_str for sig in signatures):
            detected.append(tech)
    return sorted(set(detected))


def parse_website(domain: str) -> dict:
    """Fetch and parse a website for company info and tech stack."""
    info = {
        "title": None,
        "description": None,
        "tech_stack": [],
        "social_links": [],
        "http_status": None,
    }

    if not HAS_HTTPX or not HAS_BS4 or not domain or is_reserved_domain(domain):
        return info

    status, html, headers = _fetch_page(domain, timeout=8.0)
    info["http_status"] = status
    if status is None or not html:
        return info

    soup = BeautifulSoup(html, "html.parser")

    # Title
    title_tag = soup.find("title")
    if title_tag:
        info["title"] = title_tag.get_text(strip=True)[:300] or None

    # Meta description
    meta_desc = soup.find("meta", attrs={"name": re.compile("^description$", re.IGNORECASE)})
    if meta_desc and meta_desc.get("content"):
        info["description"] = str(meta_desc.get("content")).strip()[:500] or None

    info["tech_stack"] = detect_tech_stack(html, headers)

    # Social links
    social_hosts = ("linkedin.com", "twitter.com", "x.com", "facebook.com", "github.com")
    links = []
    for link in soup.find_all("a", href=True):
        host = (urlparse(link["href"]).hostname or "").lower()
        if any(host == h or host.endswith("." + h) for h in social_hosts) and link["href"] not in links:
            links.append(link["href"])
    info["social_links"] = links[:5]

    return info


def _claim_value(claims: dict, prop: str):
    try:
        return claims[prop][0]["mainsnak"]["datavalue"]["value"]
    except (KeyError, IndexError, TypeError):
        return None


def _claim_domains(claims: dict) -> set[str]:
    """Official website domains (P856) listed on a Wikidata entity."""
    domains = set()
    for claim in claims.get("P856", []):
        try:
            host = (urlparse(claim["mainsnak"]["datavalue"]["value"]).hostname or "").lower()
        except (KeyError, TypeError, ValueError):
            continue
        if host:
            domains.add(host[4:] if host.startswith("www.") else host)
    return domains


def query_wikidata(company_name: str, domain: str | None = None) -> dict:
    """Query Wikidata for company firmographics.

    With ``domain`` the entity is accepted only when its official website on
    Wikidata is that domain, so a company is never given the facts of another
    one that happens to share its name. Without ``domain`` the first search hit
    is returned and ``verified`` is False.
    """
    info = {
        "wikidata_id": None,
        "industry": None,
        "hq_location": None,
        "founded_year": None,
        "employee_count": None,
        "verified": False,
    }

    if not HAS_HTTPX or not company_name or not str(company_name).strip():
        return info

    headers = {"User-Agent": _USER_AGENT}
    wanted = (domain or "").strip().lower()
    wanted = wanted[4:] if wanted.startswith("www.") else wanted

    try:
        resp = httpx.get(
            "https://www.wikidata.org/w/api.php",
            params={"action": "wbsearchentities", "search": str(company_name).strip(), "language": "en",
                    "format": "json", "limit": 3 if wanted else 1, "type": "item"},
            timeout=8.0, headers=headers,
        )
        candidates = [hit["id"] for hit in resp.json().get("search", []) if hit.get("id")]

        for entity_id in candidates:
            resp = httpx.get(f"https://www.wikidata.org/wiki/Special:EntityData/{entity_id}.json",
                             timeout=8.0, headers=headers, follow_redirects=True)
            claims = resp.json().get("entities", {}).get(entity_id, {}).get("claims", {})

            if wanted:
                sites = _claim_domains(claims)
                if not any(site == wanted or site.endswith("." + wanted) or wanted.endswith("." + site)
                           for site in sites):
                    continue
                info["verified"] = True

            info["wikidata_id"] = entity_id
            industry = _claim_value(claims, "P452")
            if isinstance(industry, dict):
                info["industry"] = industry.get("id")  # a Wikidata item id; the label needs another lookup
            hq = _claim_value(claims, "P159")
            if isinstance(hq, dict):
                info["hq_location"] = hq.get("id")
            founded = _claim_value(claims, "P571")
            if isinstance(founded, dict) and founded.get("time"):
                info["founded_year"] = str(founded["time"])[:5].lstrip("+")
            employees = _claim_value(claims, "P1128")
            if isinstance(employees, dict) and employees.get("amount"):
                info["employee_count"] = str(employees["amount"]).lstrip("+")
            break

    except Exception:
        pass

    return info


def _record_domain(row: pd.Series) -> str | None:
    """Company domain of a record: a cleaned website or domain column, else the email's domain."""
    canonical = [c for c in row.index if str(c).lower().endswith("_canonical")]
    raw = [c for c in row.index if str(c).lower() in ("domain", "website", "company_domain", "url")]
    for col in canonical + raw:
        value = cols.text(row[col]).lower()
        value = re.sub(r"^https?://", "", value).split("/")[0]
        value = value[4:] if value.startswith("www.") else value
        if value and "." in value and " " not in value and "@" not in value:
            return value
    return None


def _record_company(row: pd.Series) -> str | None:
    for col in row.index:
        if str(col).lower() in ("company", "company_name", "organization", "organisation", "account", "account_name"):
            if cols.is_filled(row[col]):
                return cols.text(row[col])
    return None


def _enrich_domain(domain: str, company: str | None, use_wikidata: bool = True) -> dict:
    """All lookups for one company domain. Called once per distinct domain."""
    fields: dict = {}
    liveness = check_domain_liveness(domain)
    status = liveness["status"]

    if status == "reserved":
        fields["enrichment_note"] = "example or test domain, not looked up"
        return fields
    if status == "error":
        fields["enrichment_note"] = "DNS could not be reached, not looked up"
        fields["_network_error"] = True
        return fields

    fields["domain_live"] = bool(liveness["dns_resolves"])
    if status == "no_dns":
        fields["enrichment_note"] = "domain does not exist"
        return fields
    if status == "private":
        fields["enrichment_note"] = "domain points at a private address, not fetched"
        return fields

    fields["http_status"] = liveness["http_status"]
    notes = ["website reachable" if liveness["http_status"] else "domain exists, website did not answer"]

    if HAS_HTTPX and HAS_BS4 and liveness["http_status"]:
        site = parse_website(domain)
        if site["title"]:
            fields["website_title"] = site["title"]
        if site["description"]:
            fields["website_description"] = site["description"]
        if site["tech_stack"]:
            fields["tech_stack"] = ", ".join(site["tech_stack"])

    if use_wikidata and company and HAS_HTTPX:
        wiki = query_wikidata(company, domain)
        if wiki["verified"] and wiki["wikidata_id"]:
            fields["wikidata_id"] = wiki["wikidata_id"]
            if wiki["founded_year"]:
                fields["founded_year"] = wiki["founded_year"]
            if wiki["employee_count"]:
                fields["employee_count"] = wiki["employee_count"]
            notes.append("matched on Wikidata by website")

    fields["enrichment_note"] = "; ".join(notes)
    return fields


_SOURCES = {"domain_live": ("dns_check", 1.0), "website_title": ("website_parse", 0.9),
            "website_description": ("website_parse", 0.85), "tech_stack": ("html_signature_detect", 0.8),
            "wikidata_id": ("wikidata", 0.95), "founded_year": ("wikidata", 0.9),
            "employee_count": ("wikidata", 0.85)}


def enrich_record(row: pd.Series, idx: int, audit: AuditLog) -> dict:
    """Run the enrichment waterfall for a single record."""
    domain = _record_domain(row)
    if not domain:
        return {}
    fields = _enrich_domain(domain, _record_company(row))
    fields.pop("_network_error", None)
    for field, value in fields.items():
        if field in _SOURCES and value not in (None, False):
            audit.log_enrichment(idx, field, None, value, *_SOURCES[field])
    return fields


def enrich_dataframe(df: pd.DataFrame, audit: AuditLog, max_records: int | None = None,
                     budget_seconds: float | None = DEFAULT_BUDGET_SECONDS, use_wikidata: bool = True) -> pd.DataFrame:
    """Run enrichment waterfall on the full dataset.

    Each distinct company domain is looked up once and the result is shared by
    every record of that company. The work stops when DNS is clearly
    unreachable or the time budget runs out; records that were not reached say
    so in ``enrichment_note``. ``df.attrs["enrichment"]`` holds a summary.
    """
    df = df.copy()
    for col in ENRICHMENT_COLUMNS:
        if col in _STATUS_COLUMNS or col not in df.columns:
            df[col] = pd.Series(None, index=df.index, dtype=object)
        else:
            df[col] = df[col].astype(object)  # a column that came with the data: only blanks get filled

    rows = list(df.index[: max_records] if max_records else df.index)
    record_domains = {idx: _record_domain(df.loc[idx]) for idx in rows}
    companies: dict[str, str | None] = {}
    for idx, domain in record_domains.items():
        if domain and domain not in companies:
            companies[domain] = _record_company(df.loc[idx])

    summary = {"records": len(df), "records_with_domain": sum(1 for d in record_domains.values() if d),
               "distinct_domains": len(companies), "domains_checked": 0, "live": 0, "not_live": 0,
               "reserved": 0, "not_reached": 0, "wikidata_matches": 0, "network": "ok"}

    deadline = time.monotonic() + budget_seconds if budget_seconds else None
    results: dict[str, dict] = {}
    consecutive_errors = 0
    for domain, company in companies.items():
        if consecutive_errors >= 3:
            summary["network"] = "unreachable"
            results[domain] = {"enrichment_note": "DNS could not be reached, not looked up"}
            summary["not_reached"] += 1
            continue
        if deadline and time.monotonic() > deadline and not is_reserved_domain(domain):
            summary["network"] = "time_budget_reached" if summary["network"] == "ok" else summary["network"]
            results[domain] = {"enrichment_note": "not looked up: time budget for this run was used up"}
            summary["not_reached"] += 1
            continue

        fields = _enrich_domain(domain, company, use_wikidata=use_wikidata)
        if fields.pop("_network_error", False):
            consecutive_errors += 1
            summary["not_reached"] += 1
        else:
            consecutive_errors = 0
            if is_reserved_domain(domain):
                summary["reserved"] += 1
            else:
                summary["domains_checked"] += 1
                summary["live" if fields.get("domain_live") else "not_live"] += 1
                summary["wikidata_matches"] += 1 if fields.get("wikidata_id") else 0
        results[domain] = fields

    for idx, domain in record_domains.items():
        if not domain:
            df.at[idx, "enrichment_note"] = "no company domain on this record"
            continue
        for field, value in results.get(domain, {}).items():
            if field not in _STATUS_COLUMNS and cols.is_filled(df.at[idx, field]):
                continue  # keep the value the list already had
            df.at[idx, field] = value
            if field in _SOURCES and value not in (None, False):
                audit.log_enrichment(idx, field, None, value, *_SOURCES[field])

    summary["note"] = {
        "ok": "Each distinct company domain was looked up once.",
        "unreachable": "DNS could not be reached, so nothing was looked up. The data is unchanged.",
        "time_budget_reached": "The time budget ran out before every domain was looked up. Run Enrich again to continue.",
    }[summary["network"]]
    if summary["reserved"] and not summary["domains_checked"] and summary["network"] == "ok":
        summary["note"] = ("Every domain in this list is an example or test domain (such as .example), "
                           "so there was nothing to look up. Real domains are checked for DNS, website and tech stack.")
    df.attrs["enrichment"] = summary
    return df


def enrich_single_domain(domain: str, company_name: str | None = None) -> dict:
    """Enrich a single company domain: liveness, website title and description, tech stack, public data.

    ``company_name`` is what Wikidata is searched for; without it the first part
    of the domain is used. A Wikidata entry is used only when its official
    website matches the domain.
    """
    domain = re.sub(r"^https?://", "", (domain or "").strip().lower()).split("/")[0]
    domain = domain[4:] if domain.startswith("www.") else domain
    result = {"domain": domain, "dns_alive": False, "status": None, "title": None, "description": None,
              "tech_stack": [], "founded_year": None, "employee_count": None, "headquarters": None}
    if not domain or "." not in domain:
        result["status"] = "not a domain"
        return result

    liveness = check_domain_liveness(domain)
    result["dns_alive"] = bool(liveness["dns_resolves"])
    result["status"] = liveness["status"]
    if liveness["status"] != "live":
        return result

    site = parse_website(domain)
    result["title"] = site["title"]
    result["description"] = site["description"]
    result["tech_stack"] = site["tech_stack"]

    wiki = query_wikidata(cols.text(company_name) or domain.split(".")[0], domain)
    if wiki["verified"]:
        result["founded_year"] = wiki["founded_year"]
        result["employee_count"] = wiki["employee_count"]
        result["headquarters"] = wiki["hq_location"]
        result["wikidata_id"] = wiki["wikidata_id"]

    return result
