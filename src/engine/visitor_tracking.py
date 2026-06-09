"""Website visitor tracking — identify companies visiting your site."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


# Sample IP-to-company database (in production would use MaxMind/Clearbit)
SAMPLE_IP_RANGES = {
    "18.0.0.0/8": {"company": "Amazon/AWS", "industry": "Technology"},
    "17.0.0.0/8": {"company": "Apple Inc.", "industry": "Technology"},
    "20.0.0.0/8": {"company": "Microsoft", "industry": "Technology"},
    "35.0.0.0/8": {"company": "Google", "industry": "Technology"},
    "13.0.0.0/8": {"company": "Amazon/AWS", "industry": "Technology"},
}

# Bot user agents to filter
BOT_PATTERNS = [
    "bot", "crawler", "spider", "scraper", "wget", "curl",
    "python-requests", "java/", "go-http-client", "headlesschrome",
    "phantomjs", "selenium", "puppeteer", "googlebot", "bingbot",
    "yandexbot", "baiduspider", "facebookexternalhit", "twitterbot",
    "slackbot", "linkedinbot", "semrushbot", "ahrefsbot",
]


class VisitorTracker:
    """Track and identify website visitors."""

    def __init__(self):
        self.visits: list[dict] = []
        self.identified_companies: dict[str, dict] = {}
        self.page_views: dict[str, list[dict]] = defaultdict(list)  # company -> views
        self.visitor_profiles: dict[str, dict] = {}  # visitor_id -> profile
        self.alerts: list[dict] = []
        self.target_accounts: set[str] = set()

    def track_visit(self, ip: str, page: str, user_agent: str = "",
                    referrer: str = "", visitor_id: str = None) -> dict:
        """Record a page visit."""
        # Filter bots
        if self._is_bot(user_agent):
            return {"tracked": False, "reason": "bot_filtered"}

        # Identify company from IP
        company = self._identify_company(ip)

        visit = {
            "ip": ip,
            "page": page,
            "user_agent": user_agent,
            "referrer": referrer,
            "visitor_id": visitor_id or ip,
            "company": company,
            "timestamp": datetime.now().isoformat(),
            "is_target_account": company.get("company", "") in self.target_accounts if company else False,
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
                    "pages_viewed": [],
                    "visit_days": set(),
                }
            self.identified_companies[cname]["last_seen"] = visit["timestamp"]
            self.identified_companies[cname]["total_visits"] += 1
            self.identified_companies[cname]["pages_viewed"].append(page)
            self.identified_companies[cname]["visit_days"].add(
                datetime.now().strftime("%Y-%m-%d")
            )

            self.page_views[cname].append({"page": page, "timestamp": visit["timestamp"]})

            # Alert for target accounts
            if visit["is_target_account"]:
                self._create_alert(cname, page)

        return {"tracked": True, "company": company, "visit": visit}

    def add_target_account(self, company_name: str) -> dict:
        self.target_accounts.add(company_name)
        return {"added": company_name, "total_targets": len(self.target_accounts)}

    def remove_target_account(self, company_name: str) -> dict:
        self.target_accounts.discard(company_name)
        return {"removed": company_name}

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
                "is_target": cname in self.target_accounts,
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
            "unique_pages": len(set(data["pages_viewed"])),
            "unique_days": len(data["visit_days"]),
            "first_seen": data["first_seen"],
            "last_seen": data["last_seen"],
            "top_pages": dict(sorted(page_counts.items(), key=lambda x: -x[1])[:10]),
            "recent_visits": views[-10:],
            "engagement_score": self._compute_engagement(data),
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
        """Get visit frequency metrics across all tracked companies."""
        frequencies = {}
        for cname, data in self.identified_companies.items():
            days = len(data["visit_days"])
            frequencies[cname] = {
                "total_visits": data["total_visits"],
                "unique_days": days,
                "avg_pages_per_visit": round(len(data["pages_viewed"]) / max(data["total_visits"], 1), 1),
                "engagement": self._compute_engagement(data),
            }
        return frequencies

    def get_alerts(self, limit: int = 20) -> list[dict]:
        return self.alerts[-limit:]

    def get_tracking_script(self, endpoint_url: str = "/api/track") -> str:
        """Generate JavaScript tracking snippet."""
        return f"""<script>
(function() {{
  var endpoint = '{endpoint_url}';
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
        return {
            "total_visits": len(self.visits),
            "identified_companies": len(self.identified_companies),
            "target_account_visits": sum(
                1 for v in self.visits if v.get("is_target_account")
            ),
            "bots_filtered": sum(1 for v in self.visits if not v.get("tracked", True)),
            "target_accounts": len(self.target_accounts),
            "recent_alerts": self.alerts[-5:],
            "top_companies": self.get_identified_companies(10),
        }

    def _identify_company(self, ip: str) -> dict | None:
        """Identify company from IP address."""
        # Simplified IP matching (production would use proper CIDR)
        first_octet = ip.split(".")[0] if "." in ip else ""
        for ip_range, company in SAMPLE_IP_RANGES.items():
            range_first = ip_range.split(".")[0]
            if first_octet == range_first:
                return company
        return None

    def _is_bot(self, user_agent: str) -> bool:
        """Check if user agent is a bot."""
        ua_lower = user_agent.lower()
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
