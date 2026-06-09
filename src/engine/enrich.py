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


# Known tech signatures in HTML/headers (200+)
TECH_SIGNATURES = {
    # --- Analytics & Tracking ---
    "Google Analytics": ["google-analytics.com", "gtag/js", "ga.js", "analytics.js"],
    "Google Tag Manager": ["googletagmanager.com", "gtm.js"],
    "Google Analytics 4": ["gtag('config'", "G-"],
    "Adobe Analytics": ["omtrdc.net", "sc.omtrdc", "s_code.js", "appmeasurement"],
    "Mixpanel": ["mixpanel.com", "mixpanel.init"],
    "Amplitude": ["amplitude.com", "cdn.amplitude.com"],
    "Heap": ["heap-api.com", "heapanalytics.com"],
    "Segment": ["cdn.segment.com", "analytics.js", "segment.io"],
    "Hotjar": ["hotjar.com", "static.hotjar.com"],
    "FullStory": ["fullstory.com", "fs.js"],
    "Mouseflow": ["mouseflow.com"],
    "Lucky Orange": ["luckyorange.com"],
    "Crazy Egg": ["crazyegg.com"],
    "Pendo": ["pendo.io", "cdn.pendo.io"],
    "Plausible": ["plausible.io"],
    "Matomo": ["matomo.js", "piwik.js"],
    "Clicky": ["clicky.com", "static.getclicky.com"],
    "Kissmetrics": ["kissmetrics.com"],
    "Snowplow": ["snowplow", "sp.js"],
    "PostHog": ["posthog.com", "ph.js"],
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
    "Mailchimp": ["mailchimp.com", "mc.js", "chimpstatic.com"],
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
    "React": ["react", "_next/static", "__next"],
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
    "AWS": ["amazonaws.com", "aws."],
    "AWS CloudFront": ["cloudfront.net"],
    "Google Cloud": ["googleapis.com", "storage.googleapis.com"],
    "Azure": ["azure.com", "azurewebsites.net", "azureedge.net"],
    "Vercel": ["vercel.app", "vercel.com"],
    "Netlify": ["netlify.app", "netlify.com"],
    "Heroku": ["herokuapp.com"],
    "DigitalOcean": ["digitaloceanspaces.com"],
    "Fastly": ["fastly.net", "fastly.com"],
    "Akamai": ["akamai.net", "akamaihd.net"],
    "Nginx": ["nginx"],
    "Apache": ["apache"],
    "Docker": ["docker"],
    "Kubernetes": ["k8s"],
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


def enrich_single_domain(domain: str) -> dict:
    """Enrich a single company domain — tech stack, DNS, public data."""
    from engine.audit import AuditLog
    audit = AuditLog()

    result = {"domain": domain}

    # DNS check
    dns_info = check_domain_dns(domain)
    result["dns_alive"] = dns_info.get("alive", False)

    # Website parse
    if dns_info.get("alive"):
        web_info = parse_website(domain)
        result["title"] = web_info.get("title")
        result["description"] = web_info.get("description")
        result["tech_stack"] = web_info.get("technologies", [])
    else:
        result["title"] = None
        result["description"] = None
        result["tech_stack"] = []

    # Wikidata
    wiki_info = wikidata_company_lookup(domain.split(".")[0])
    if wiki_info:
        result["founded_year"] = wiki_info.get("founded")
        result["employee_count"] = wiki_info.get("employees")
        result["headquarters"] = wiki_info.get("headquarters")

    return result
