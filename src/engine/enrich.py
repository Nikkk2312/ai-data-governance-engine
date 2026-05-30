"""Enrichment engine — multi-source waterfall with verification layer.

Free enrichment sources:
- Website parse (title, meta description, tech signatures)
- DNS/domain liveness check
- Wikidata API for company firmographics
- Tech-stack detection from HTML signatures
"""

from __future__ import annotations

import re
import socket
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

from engine.audit import AuditLog


# Known tech signatures in HTML/headers
TECH_SIGNATURES = {
    "Google Analytics": ["google-analytics.com", "gtag/js", "ga.js", "analytics.js"],
    "Google Tag Manager": ["googletagmanager.com", "gtm.js"],
    "HubSpot": ["js.hs-scripts.com", "hs-analytics", "hubspot"],
    "Salesforce": ["pardot.com", "salesforce.com", "force.com"],
    "Intercom": ["intercom.io", "intercomcdn.com"],
    "Drift": ["drift.com", "driftt.com"],
    "Segment": ["cdn.segment.com", "analytics.js"],
    "Mixpanel": ["mixpanel.com"],
    "Hotjar": ["hotjar.com", "static.hotjar.com"],
    "Zendesk": ["zendesk.com", "zdassets.com"],
    "WordPress": ["wp-content", "wp-includes"],
    "Shopify": ["cdn.shopify.com", "myshopify.com"],
    "React": ["react", "_next/static", "__next"],
    "Vue.js": ["vue.js", "vue.min.js", "vuejs"],
    "Stripe": ["js.stripe.com", "stripe.com"],
    "Cloudflare": ["cloudflare", "cf-ray"],
    "AWS": ["amazonaws.com", "aws."],
    "Marketo": ["marketo.com", "munchkin.js"],
    "Mailchimp": ["mailchimp.com", "mc.js"],
    "LinkedIn Insight": ["snap.licdn.com", "linkedin.com/px"],
    "Facebook Pixel": ["connect.facebook.net", "fbevents.js", "fbq("],
    "TikTok Pixel": ["analytics.tiktok.com"],
}


def check_domain_liveness(domain: str) -> dict:
    """Check if a domain resolves and is live."""
    result = {"domain": domain, "dns_resolves": False, "http_status": None}

    try:
        socket.gethostbyname(domain)
        result["dns_resolves"] = True
    except (socket.gaierror, socket.timeout):
        return result

    if HAS_HTTPX:
        try:
            resp = httpx.get(f"https://{domain}", timeout=5.0, follow_redirects=True)
            result["http_status"] = resp.status_code
        except Exception:
            try:
                resp = httpx.get(f"http://{domain}", timeout=5.0, follow_redirects=True)
                result["http_status"] = resp.status_code
            except Exception:
                pass

    return result


def parse_website(domain: str) -> dict:
    """Fetch and parse a website for company info and tech stack."""
    info = {
        "title": None,
        "description": None,
        "tech_stack": [],
        "social_links": [],
    }

    if not HAS_HTTPX or not HAS_BS4:
        return info

    try:
        resp = httpx.get(f"https://{domain}", timeout=8.0, follow_redirects=True)
        html = resp.text
        headers = dict(resp.headers)
    except Exception:
        try:
            resp = httpx.get(f"http://{domain}", timeout=8.0, follow_redirects=True)
            html = resp.text
            headers = dict(resp.headers)
        except Exception:
            return info

    soup = BeautifulSoup(html, "html.parser")

    # Title
    title_tag = soup.find("title")
    if title_tag:
        info["title"] = title_tag.get_text(strip=True)

    # Meta description
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc:
        info["description"] = meta_desc.get("content", "")

    # Tech stack detection
    html_lower = html.lower()
    header_str = str(headers).lower()
    detected_tech = []

    for tech, signatures in TECH_SIGNATURES.items():
        for sig in signatures:
            if sig.lower() in html_lower or sig.lower() in header_str:
                detected_tech.append(tech)
                break

    info["tech_stack"] = sorted(set(detected_tech))

    # Social links
    social_patterns = ["linkedin.com", "twitter.com", "x.com", "facebook.com", "github.com"]
    for link in soup.find_all("a", href=True):
        href = link["href"]
        for pattern in social_patterns:
            if pattern in href:
                info["social_links"].append(href)
                break

    info["social_links"] = list(set(info["social_links"]))[:5]

    return info


def query_wikidata(company_name: str) -> dict:
    """Query Wikidata for company firmographics."""
    info = {
        "wikidata_id": None,
        "industry": None,
        "hq_location": None,
        "founded_year": None,
        "employee_count": None,
    }

    if not HAS_HTTPX:
        return info

    try:
        # Search for entity
        search_url = "https://www.wikidata.org/w/api.php"
        params = {
            "action": "wbsearchentities",
            "search": company_name,
            "language": "en",
            "format": "json",
            "limit": 1,
            "type": "item",
        }
        resp = httpx.get(search_url, params=params, timeout=10.0)
        data = resp.json()

        if not data.get("search"):
            return info

        entity_id = data["search"][0]["id"]
        info["wikidata_id"] = entity_id

        # Fetch entity details
        entity_url = f"https://www.wikidata.org/wiki/Special:EntityData/{entity_id}.json"
        resp = httpx.get(entity_url, timeout=10.0)
        entity_data = resp.json()
        claims = entity_data.get("entities", {}).get(entity_id, {}).get("claims", {})

        # P452 = industry
        if "P452" in claims:
            industry_id = claims["P452"][0]["mainsnak"]["datavalue"]["value"]["id"]
            info["industry"] = industry_id  # Would need another lookup for label

        # P159 = headquarters location
        if "P159" in claims:
            hq_id = claims["P159"][0]["mainsnak"]["datavalue"]["value"]["id"]
            info["hq_location"] = hq_id

        # P571 = inception/founded
        if "P571" in claims:
            time_val = claims["P571"][0]["mainsnak"]["datavalue"]["value"]["time"]
            info["founded_year"] = time_val[:5].lstrip("+")

        # P1128 = employees
        if "P1128" in claims:
            info["employee_count"] = claims["P1128"][0]["mainsnak"]["datavalue"]["value"]["amount"]

    except Exception:
        pass

    return info


def enrich_record(row: pd.Series, idx: int, audit: AuditLog) -> dict:
    """Run the enrichment waterfall for a single record."""
    enriched_fields = {}
    domain = None

    # Find domain (check various column naming patterns)
    domain_cols = [c for c in row.index if "canonical" in c.lower() or "domain" in c.lower()]
    for col in domain_cols:
        val = row[col]
        if pd.notna(val) and isinstance(val, str) and "." in val and " " not in val:
            domain = val
            break

    if not domain or not isinstance(domain, str):
        return enriched_fields

    # Step 1: Domain liveness
    liveness = check_domain_liveness(domain)
    enriched_fields["domain_live"] = liveness["dns_resolves"]
    enriched_fields["http_status"] = liveness["http_status"]

    if liveness["dns_resolves"]:
        audit.log_enrichment(idx, "domain_live", None, True, "dns_check", 1.0)

    # Step 2: Website parse (if httpx + bs4 available)
    if HAS_HTTPX and HAS_BS4 and liveness["dns_resolves"]:
        website_info = parse_website(domain)

        if website_info["title"]:
            enriched_fields["website_title"] = website_info["title"]
            audit.log_enrichment(idx, "website_title", None, website_info["title"], "website_parse", 0.9)

        if website_info["description"]:
            enriched_fields["website_description"] = website_info["description"]
            audit.log_enrichment(idx, "website_description", None, website_info["description"], "website_parse", 0.85)

        if website_info["tech_stack"]:
            enriched_fields["tech_stack"] = ", ".join(website_info["tech_stack"])
            audit.log_enrichment(idx, "tech_stack", None, enriched_fields["tech_stack"], "html_signature_detect", 0.8)

    # Step 3: Wikidata (for larger/known companies)
    company_name = None
    for col in row.index:
        if "company" in col.lower() and "clean" not in col.lower():
            company_name = row[col]
            break

    if company_name and HAS_HTTPX:
        wiki_info = query_wikidata(str(company_name))
        if wiki_info["wikidata_id"]:
            enriched_fields["wikidata_id"] = wiki_info["wikidata_id"]
            audit.log_enrichment(idx, "wikidata_id", None, wiki_info["wikidata_id"], "wikidata", 0.95)

        if wiki_info["founded_year"]:
            enriched_fields["founded_year"] = wiki_info["founded_year"]
            audit.log_enrichment(idx, "founded_year", None, wiki_info["founded_year"], "wikidata", 0.9)

        if wiki_info["employee_count"]:
            enriched_fields["employee_count"] = wiki_info["employee_count"]
            audit.log_enrichment(idx, "employee_count", None, wiki_info["employee_count"], "wikidata", 0.85)

    return enriched_fields


def enrich_dataframe(df: pd.DataFrame, audit: AuditLog, max_records: int | None = None) -> pd.DataFrame:
    """Run enrichment waterfall on the full dataset."""
    df = df.copy()
    limit = max_records or len(df)

    # Initialize enrichment columns
    new_cols = ["domain_live", "http_status", "website_title", "website_description",
                "tech_stack", "wikidata_id", "founded_year", "employee_count"]
    for col in new_cols:
        if col not in df.columns:
            df[col] = None

    for idx in range(min(limit, len(df))):
        row = df.iloc[idx]
        enriched = enrich_record(row, idx, audit)
        for field, value in enriched.items():
            df.at[idx, field] = value

    return df
