"""Competitor intelligence: keep track of which companies compete and who uses whose product.

Two different facts are stored and never mixed up:

* "competes with": two companies sell against each other (``add_competitor``).
* "uses": a company is a customer of a vendor (``add_usage``, or a signal of
  type "uses_competitor" with data {"competitor": name}).

Everything here is what callers record. Nothing is looked up.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime

# Signal types that say "this company uses that vendor's product".
USAGE_SIGNAL_TYPES = {"uses_competitor", "using_competitor", "uses", "customer_of"}


def _name(value) -> str:
    return str(value).strip() if value is not None else ""


class CompetitorIntelligence:
    """Tracks competitor relationships, product usage and competitive signals."""

    def __init__(self):
        self.competitor_map: dict[str, set] = defaultdict(set)  # company -> competitors
        self.competitive_signals: list[dict] = []
        self.market_segments: dict[str, set] = defaultdict(set)  # segment -> companies
        self.vendor_usage: dict[str, dict] = defaultdict(dict)  # vendor -> {company: source}

    def add_competitor(self, company: str, competitor: str,
                       segment: str = "", source: str = "manual") -> dict:
        """Record that two companies compete with each other."""
        company, competitor = _name(company), _name(competitor)
        if not company or not competitor:
            return {"error": "Both company and competitor are needed"}
        if company == competitor:
            return {"error": "A company cannot be its own competitor"}

        self.competitor_map[company].add(competitor)
        self.competitor_map[competitor].add(company)  # Bidirectional

        if segment:
            self.market_segments[segment].add(company)
            self.market_segments[segment].add(competitor)

        return {
            "company": company,
            "competitor": competitor,
            "segment": segment,
            "total_competitors": len(self.competitor_map[company]),
        }

    def add_bulk_competitors(self, relationships: list[dict]) -> dict:
        """Add multiple competitive relationships. Rows that cannot be read are skipped and counted."""
        added = 0
        skipped = 0
        for rel in relationships or []:
            if not isinstance(rel, dict):
                skipped += 1
                continue
            result = self.add_competitor(
                company=rel.get("company"),
                competitor=rel.get("competitor"),
                segment=rel.get("segment", ""),
                source=rel.get("source", "manual"),
            )
            if "error" in result:
                skipped += 1
            else:
                added += 1
        return {"added": added, "skipped": skipped}

    def add_usage(self, company: str, vendor: str, source: str = "manual") -> dict:
        """Record that a company uses a vendor's product (is its customer)."""
        company, vendor = _name(company), _name(vendor)
        if not company or not vendor:
            return {"error": "Both company and vendor are needed"}
        if company == vendor:
            return {"error": "A company cannot be its own customer"}
        self.vendor_usage[vendor][company] = source
        return {"company": company, "uses": vendor, "source": source,
                "total_known_users": len(self.vendor_usage[vendor])}

    def get_competitors(self, company: str) -> list[str]:
        """Get all known competitors for a company."""
        return sorted(self.competitor_map.get(company, set()))

    def get_market_segment(self, segment: str) -> list[str]:
        """Get all companies in a market segment."""
        return sorted(self.market_segments.get(segment, set()))

    def record_signal(self, company: str, signal_type: str,
                      description: str = "", data: dict = None) -> dict:
        """Record a competitive signal (e.g., competitor adopting tech, losing customer).

        A signal of type "uses_competitor" with data {"competitor": name}
        also records that the company uses that vendor's product.
        """
        data = data if isinstance(data, dict) else {}
        signal = {
            "company": company,
            "signal_type": signal_type,
            "description": description,
            "data": data,
            "competitors_affected": sorted(self.competitor_map.get(company, set())),
            "timestamp": datetime.now().isoformat(),
        }
        self.competitive_signals.append(signal)

        if str(signal_type).strip().lower() in USAGE_SIGNAL_TYPES:
            vendor = data.get("competitor") or data.get("vendor")
            if vendor:
                self.add_usage(company, vendor, source="signal")
        return signal

    def find_displacement_opportunities(self, target_competitor: str) -> list[dict]:
        """Find companies recorded as using a competitor's product.

        Only recorded usage counts (``add_usage`` or a "uses_competitor"
        signal). Companies that merely compete with the target are its
        rivals, not its customers, and are not listed. With no usage on
        record the list is empty.
        """
        target = _name(target_competitor)
        rivals = self.competitor_map.get(target, set())
        opportunities = []
        for company, source in sorted(self.vendor_usage.get(target, {}).items()):
            also_uses = sorted(vendor for vendor in rivals
                               if vendor != company and company in self.vendor_usage.get(vendor, {}))
            opportunities.append({
                "company": company,
                "using_competitor": target,
                "other_competitors": also_uses,
                "relationship": "uses",
                "source": source,
            })
        return opportunities

    def get_competitive_landscape(self, company: str) -> dict:
        """Get full competitive landscape for a company."""
        competitors = self.competitor_map.get(company, set())
        segments = [seg for seg, companies in self.market_segments.items()
                    if company in companies]

        # Find shared competitors
        shared_analysis = {}
        for comp in competitors:
            comp_competitors = self.competitor_map.get(comp, set())
            shared = competitors & comp_competitors - {company}
            if shared:
                shared_analysis[comp] = sorted(shared)

        return {
            "company": company,
            "direct_competitors": sorted(competitors),
            "competitor_count": len(competitors),
            "market_segments": segments,
            "shared_competitor_analysis": shared_analysis,
            "known_customers": sorted(self.vendor_usage.get(company, {})),
            "recent_signals": [s for s in self.competitive_signals[-20:]
                              if s["company"] == company or company in s.get("competitors_affected", [])],
        }

    def get_signals(self, company: str = None, limit: int = 50) -> list[dict]:
        """Get competitive signals."""
        signals = self.competitive_signals
        if company:
            signals = [s for s in signals
                      if s["company"] == company or company in s.get("competitors_affected", [])]
        return signals[-limit:]

    def list_segments(self) -> dict:
        """List all market segments."""
        return {seg: sorted(companies) for seg, companies in self.market_segments.items()}

    def get_stats(self) -> dict:
        return {
            "companies_tracked": len(self.competitor_map),
            "total_relationships": sum(len(c) for c in self.competitor_map.values()) // 2,
            "market_segments": len(self.market_segments),
            "competitive_signals": len(self.competitive_signals),
            "usage_records": sum(len(users) for users in self.vendor_usage.values()),
        }
