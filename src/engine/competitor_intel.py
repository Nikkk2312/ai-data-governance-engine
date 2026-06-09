"""Competitor intelligence — track competitive relationships between companies."""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class CompetitorIntelligence:
    """Tracks competitor relationships and competitive signals."""

    def __init__(self):
        self.competitor_map: dict[str, set] = defaultdict(set)  # company -> competitors
        self.competitive_signals: list[dict] = []
        self.market_segments: dict[str, set] = defaultdict(set)  # segment -> companies

    def add_competitor(self, company: str, competitor: str,
                       segment: str = "", source: str = "manual") -> dict:
        """Record a competitive relationship."""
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
        """Add multiple competitive relationships."""
        added = 0
        for rel in relationships:
            self.add_competitor(
                company=rel["company"],
                competitor=rel["competitor"],
                segment=rel.get("segment", ""),
                source=rel.get("source", "manual"),
            )
            added += 1
        return {"added": added}

    def get_competitors(self, company: str) -> list[str]:
        """Get all known competitors for a company."""
        return sorted(self.competitor_map.get(company, set()))

    def get_market_segment(self, segment: str) -> list[str]:
        """Get all companies in a market segment."""
        return sorted(self.market_segments.get(segment, set()))

    def record_signal(self, company: str, signal_type: str,
                      description: str = "", data: dict = None) -> dict:
        """Record a competitive signal (e.g., competitor adopting tech, losing customer)."""
        signal = {
            "company": company,
            "signal_type": signal_type,
            "description": description,
            "data": data or {},
            "competitors_affected": list(self.competitor_map.get(company, set())),
            "timestamp": datetime.now().isoformat(),
        }
        self.competitive_signals.append(signal)
        return signal

    def find_displacement_opportunities(self, target_competitor: str) -> list[dict]:
        """Find companies using a competitor (potential displacement targets)."""
        opportunities = []
        for company, competitors in self.competitor_map.items():
            if target_competitor in competitors:
                opportunities.append({
                    "company": company,
                    "using_competitor": target_competitor,
                    "other_competitors": sorted(competitors - {target_competitor}),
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
        }
