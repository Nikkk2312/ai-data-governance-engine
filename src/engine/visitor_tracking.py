"""Website visitor tracking: record page views and match visitor IPs to known ranges.

Page views are sent in by the caller. A visitor is tied to a company only when
the IP address falls inside a range in the lookup table. The built-in table is
a sample: it covers reserved documentation addresses only, so no real visitor
ever matches it and every match from it is marked "simulated". Real
identification needs ranges added with ``add_ip_range`` (from your own records
or an IP-to-company data source). Nothing is looked up over the network.
"""

from __future__ import annotations

import ipaddress
import json
from datetime import datetime, timedelta, timezone
from collections import defaultdict

from engine.columns import is_filled, text


# Sample IP-to-company table. These ranges are reserved for documentation
# (RFC 5737) and the company names are made up.
SAMPLE_IP_RANGES = {
    "192.0.2.0/24": {"company": "Northwind Demo", "industry": "Technology"},
    "198.51.100.0/24": {"company": "Harbor Sample Co", "industry": "Logistics"},
    "203.0.113.0/24": {"company": "Lakeside Example Ltd", "industry": "Retail"},
}

SAMPLE_NOTE = (
    "Matched against the built-in sample table (documentation addresses, made-up companies). "
    "Add real ranges with add_ip_range to identify real visitors."
)

# A new visit starts after this much time without a page view from the same visitor
SESSION_GAP = timedelta(minutes=30)

# Bot user agents to filter
BOT_PATTERNS = [
    "bot", "crawler", "spider", "scraper", "wget", "curl",
    "python-requests", "java/", "go-http-client", "headlesschrome",
    "phantomjs", "selenium", "puppeteer", "googlebot", "bingbot",
    "yandexbot", "baiduspider", "facebookexternalhit", "twitterbot",
    "slackbot", "linkedinbot", "semrushbot", "ahrefsbot",
]


def _parse_time(value) -> datetime | None:
    """A timestamp as UTC without tzinfo, or None when it cannot be read."""
    if isinstance(value, datetime):
        stamp = value
    elif is_filled(value):
        try:
            stamp = datetime.fromisoformat(text(value).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None
    else:
        return None
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(timezone.utc).replace(tzinfo=None)
    return stamp


class VisitorTracker:
    """Track website page views and match visitor IPs against known ranges."""

    def __init__(self):
        self.visits: list[dict] = []
        self.identified_companies: dict[str, dict] = {}
        self.page_views: dict[str, list[dict]] = defaultdict(list)  # company -> views
        self.visitor_profiles: dict[str, dict] = {}  # visitor_id -> profile
        self.alerts: list[dict] = []
        self.target_accounts: set[str] = set()
        self.bots_filtered: int = 0
        # (network, company info, source) for each range, the sample table first
        self._ranges: list[tuple] = []
        for cidr, company in SAMPLE_IP_RANGES.items():
            self._ranges.append((ipaddress.ip_network(cidr), dict(company), "sample_table"))
        # (company, visitor_id) -> time of that visitor's last page view
        self._last_view: dict[tuple, datetime] = {}

    def add_ip_range(self, cidr: str, company: str, industry: str = "") -> dict:
        """Add a real IP range for a company, in CIDR form ("192.0.2.0/24")."""
        try:
            network = ipaddress.ip_network(text(cidr), strict=False)
        except ValueError:
            return {"error": f"'{cidr}' is not a valid IP range"}
        if not text(company):
            return {"error": "company is required"}
        self._ranges.append((network, {"company": text(company), "industry": text(industry)}, "custom_table"))
        return {"added": str(network), "company": text(company), "total_ranges": len(self._ranges)}

    def track_visit(self, ip: str, page: str, user_agent: str = "",
                    referrer: str = "", visitor_id: str = None, timestamp: str = None) -> dict:
        """Record a page view.

        ``timestamp`` is when the page was viewed (ISO format). It defaults to now.
        """
        # Filter bots
        if self._is_bot(user_agent):
            self.bots_filtered += 1
            return {"tracked": False, "reason": "bot_filtered"}

        # Identify company from IP
        company, source = self._lookup(ip)
        when = _parse_time(timestamp) or datetime.now()
        simulated = source == "sample_table"

        visit = {
            "ip": ip,
            "page": page,
            "user_agent": user_agent,
            "referrer": referrer,
            "visitor_id": visitor_id or ip,
            "company": company,
            "timestamp": when.isoformat(),
            "is_target_account": self._is_target(company["company"]) if company else False,
            "company_source": source,
        }
        self.visits.append(visit)

        # Update company tracking
        if company:
            cname = company["company"]
            if cname not in self.identified_companies:
                self.identified_companies[cname] = {
                    "company": cname,
                    "industry": company.get("industry", ""),
                    "first_seen": visit["timestamp"],
                    "last_seen": visit["timestamp"],
                    "total_visits": 0,
                    "sessions": 0,
                    "pages_viewed": [],
                    "visit_days": set(),
                    "simulated": simulated,
                }
            data = self.identified_companies[cname]
            data["first_seen"] = min(data["first_seen"], visit["timestamp"])
            data["last_seen"] = max(data["last_seen"], visit["timestamp"])
            data["total_visits"] += 1
            data["pages_viewed"].append(page)
            data["visit_days"].add(when.strftime("%Y-%m-%d"))

            # A page view more than SESSION_GAP after the visitor's last one starts a new visit
            key = (cname, visit["visitor_id"])
            last = self._last_view.get(key)
            if last is None or abs(when - last) > SESSION_GAP:
                data["sessions"] += 1
            self._last_view[key] = when

            self.page_views[cname].append({"page": page, "timestamp": visit["timestamp"]})

            # Alert for target accounts
            if visit["is_target_account"]:
                self._create_alert(cname, page)

        result = {"tracked": True, "company": company, "visit": visit, "simulated": simulated}
        if simulated:
            result["note"] = SAMPLE_NOTE
        return result

    def add_target_account(self, company_name: str) -> dict:
        self.target_accounts.add(text(company_name))
        return {"added": company_name, "total_targets": len(self.target_accounts)}

    def remove_target_account(self, company_name: str) -> dict:
        wanted = text(company_name).lower()
        self.target_accounts = {name for name in self.target_accounts if name.lower() != wanted}
        return {"removed": company_name}

    def _is_target(self, company_name: str) -> bool:
        """True when the company is a target account. Case and outer spaces do not matter."""
        wanted = text(company_name).lower()
        return bool(wanted) and any(name.lower() == wanted for name in self.target_accounts)

    def get_identified_companies(self, limit: int = 50) -> list[dict]:
        """Get list of identified companies sorted by recency."""
        companies = []
        for cname, data in self.identified_companies.items():
            companies.append({
                "company": cname,
                "industry": data["industry"],
                "total_visits": data["total_visits"],
                "unique_days": len(data["visit_days"]),
                "pages_viewed": len(set(data["pages_viewed"])),
                "first_seen": data["first_seen"],
                "last_seen": data["last_seen"],
                "is_target": self._is_target(cname),
                "simulated": data.get("simulated", False),
            })
        companies.sort(key=lambda x: x["last_seen"], reverse=True)
        return companies[:limit]

    def get_company_activity(self, company_name: str) -> dict:
        """Get detailed activity for a specific company."""
        if company_name not in self.identified_companies:
            return {"error": "Company not found"}

        data = self.identified_companies[company_name]
        views = self.page_views.get(company_name, [])

        # Page frequency
        page_counts = defaultdict(int)
        for v in views:
            page_counts[v["page"]] += 1

        return {
            "company": company_name,
            "total_visits": data["total_visits"],
            "sessions": data["sessions"],
            "unique_pages": len(set(data["pages_viewed"])),
            "unique_days": len(data["visit_days"]),
            "first_seen": data["first_seen"],
            "last_seen": data["last_seen"],
            "top_pages": dict(sorted(page_counts.items(), key=lambda x: -x[1])[:10]),
            "recent_visits": views[-10:],
            "engagement_score": self._compute_engagement(data),
            "simulated": data.get("simulated", False),
        }

    def get_page_analytics(self, page: str) -> dict:
        """Get visitor analytics for a specific page."""
        page_visits = [v for v in self.visits if v["page"] == page]
        companies = set()
        for v in page_visits:
            if v.get("company"):
                companies.add(v["company"].get("company", ""))

        return {
            "page": page,
            "total_visits": len(page_visits),
            "unique_companies": len(companies),
            "companies": list(companies),
        }

    def get_visit_frequency(self) -> dict:
        """Get visit frequency metrics across all tracked companies.

        ``total_visits`` counts page views. ``sessions`` counts visits: page
        views by one visitor with no gap longer than 30 minutes.
        """
        frequencies = {}
        for cname, data in self.identified_companies.items():
            days = len(data["visit_days"])
            sessions = max(data.get("sessions", 0), 1)
            frequencies[cname] = {
                "total_visits": data["total_visits"],
                "sessions": data.get("sessions", 0),
                "unique_days": days,
                "avg_pages_per_visit": round(len(data["pages_viewed"]) / sessions, 1),
                "engagement": self._compute_engagement(data),
            }
        return frequencies

    def get_alerts(self, limit: int = 20) -> list[dict]:
        return self.alerts[-limit:]

    def get_tracking_script(self, endpoint_url: str = "/api/track") -> str:
        """Generate JavaScript tracking snippet."""
        endpoint = json.dumps(text(endpoint_url) or "/api/track").replace("</", "<\\/")
        return f"""<script>
(function() {{
  var endpoint = {endpoint};
  var visitorId = localStorage.getItem('_vid') || (function() {{
    var id = 'v_' + Math.random().toString(36).substr(2, 9);
    localStorage.setItem('_vid', id);
    return id;
  }})();

  function track() {{
    fetch(endpoint, {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{
        page: window.location.pathname,
        referrer: document.referrer,
        visitor_id: visitorId,
        title: document.title,
        timestamp: new Date().toISOString()
      }})
    }}).catch(function() {{}});
  }}

  track();
  window.addEventListener('popstate', track);
}})();
</script>"""

    def get_dashboard(self) -> dict:
        """Get visitor tracking dashboard summary."""
        custom_ranges = sum(1 for _, _, source in self._ranges if source == "custom_table")
        dashboard = {
            "total_visits": len(self.visits),
            "identified_companies": len(self.identified_companies),
            "target_account_visits": sum(
                1 for v in self.visits if v.get("is_target_account")
            ),
            "bots_filtered": self.bots_filtered,
            "target_accounts": len(self.target_accounts),
            "recent_alerts": self.alerts[-5:],
            "top_companies": self.get_identified_companies(10),
            "custom_ip_ranges": custom_ranges,
            "simulated": custom_ranges == 0,
        }
        if custom_ranges == 0:
            dashboard["note"] = SAMPLE_NOTE
        return dashboard

    def _lookup(self, ip) -> tuple[dict | None, str | None]:
        """The company whose range holds the IP, and which table it came from.

        The most specific range wins. An address that cannot be read matches nothing.
        """
        try:
            address = ipaddress.ip_address(text(ip))
        except ValueError:
            return None, None
        best = None
        for network, company, source in self._ranges:
            if address.version == network.version and address in network:
                if best is None or network.prefixlen > best[0].prefixlen:
                    best = (network, company, source)
        if best is None:
            return None, None
        return dict(best[1]), best[2]

    def _identify_company(self, ip: str) -> dict | None:
        """Identify company from IP address (None when no known range holds it)."""
        return self._lookup(ip)[0]

    def _is_bot(self, user_agent: str) -> bool:
        """Check if user agent is a bot."""
        ua_lower = text(user_agent).lower()
        return any(bot in ua_lower for bot in BOT_PATTERNS)

    def _compute_engagement(self, data: dict) -> str:
        """Compute engagement level."""
        visits = data["total_visits"]
        days = len(data["visit_days"])
        pages = len(set(data["pages_viewed"]))

        score = visits * 0.3 + days * 0.4 + pages * 0.3
        if score >= 10:
            return "high"
        elif score >= 5:
            return "medium"
        return "low"

    def _create_alert(self, company: str, page: str):
        """Create alert for target account visit."""
        self.alerts.append({
            "type": "target_account_visit",
            "company": company,
            "page": page,
            "timestamp": datetime.now().isoformat(),
            "message": f"Target account '{company}' visited {page}",
        })
