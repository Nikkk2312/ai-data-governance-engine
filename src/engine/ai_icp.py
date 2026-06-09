"""AI-powered ICP definition — define Ideal Customer Profile from data."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd
import numpy as np


class AICPDefinition:
    """Generates ICP (Ideal Customer Profile) from closed-won data analysis."""

    def __init__(self):
        self.icp_profiles: dict[str, dict] = {}
        self.analysis_history: list[dict] = []

    def analyze_winners(self, df: pd.DataFrame, outcome_col: str = "status") -> dict:
        """Analyze closed-won records to define ICP characteristics."""
        df = df.copy()

        # Identify won records
        won_mask = df[outcome_col].astype(str).str.lower().isin([
            "won", "closed-won", "closed_won", "customer", "converted", "1", "true"
        ])

        if won_mask.sum() == 0:
            return {"error": "No won/converted records found"}

        won_df = df[won_mask]
        lost_df = df[~won_mask]

        # Analyze key dimensions
        analysis = {
            "total_records": len(df),
            "won_count": len(won_df),
            "lost_count": len(lost_df),
            "win_rate": round(len(won_df) / len(df), 3),
            "dimensions": {},
        }

        # Analyze each column
        for col in df.columns:
            if col == outcome_col:
                continue
            dim_analysis = self._analyze_dimension(col, won_df, lost_df)
            if dim_analysis:
                analysis["dimensions"][col] = dim_analysis

        # Generate ICP profile
        icp = self._generate_icp(analysis)
        analysis["generated_icp"] = icp

        self.analysis_history.append(analysis)
        return analysis

    def define_icp(self, name: str, criteria: dict, description: str = "") -> dict:
        """Manually define an ICP profile."""
        icp_id = name.lower().replace(" ", "_")
        self.icp_profiles[icp_id] = {
            "id": icp_id,
            "name": name,
            "description": description,
            "criteria": criteria,
            "created_from": "manual",
        }
        return self.icp_profiles[icp_id]

    def define_from_description(self, description: str) -> dict:
        """Parse natural language ICP description into structured criteria.

        Example: "Mid-market SaaS companies, 50-500 employees, Series A-C,
                  using HubSpot or Salesforce, VP+ decision makers"
        """
        criteria = {}

        desc_lower = description.lower()

        # Parse employee count
        import re
        emp_match = re.search(r'(\d+)\s*[-–to]+\s*(\d+)\s*employees?', desc_lower)
        if emp_match:
            criteria["employees_min"] = int(emp_match.group(1))
            criteria["employees_max"] = int(emp_match.group(2))

        # Parse revenue
        rev_match = re.search(r'\$(\d+)([mk])\s*[-–to]+\s*\$(\d+)([mk])', desc_lower)
        if rev_match:
            multipliers = {"k": 1000, "m": 1000000}
            criteria["revenue_min"] = int(rev_match.group(1)) * multipliers.get(rev_match.group(2), 1)
            criteria["revenue_max"] = int(rev_match.group(3)) * multipliers.get(rev_match.group(4), 1)

        # Parse company size segment
        if "enterprise" in desc_lower:
            criteria["segment"] = "enterprise"
        elif "mid-market" in desc_lower or "midmarket" in desc_lower:
            criteria["segment"] = "mid_market"
        elif "smb" in desc_lower or "small" in desc_lower:
            criteria["segment"] = "smb"
        elif "startup" in desc_lower:
            criteria["segment"] = "startup"

        # Parse industries
        industries = []
        industry_keywords = ["saas", "fintech", "healthcare", "ecommerce", "e-commerce",
                           "manufacturing", "retail", "technology", "finance", "education"]
        for ind in industry_keywords:
            if ind in desc_lower:
                industries.append(ind)
        if industries:
            criteria["industries"] = industries

        # Parse technologies
        tech_keywords = ["hubspot", "salesforce", "marketo", "pardot", "outreach",
                        "salesloft", "gong", "drift", "intercom"]
        techs = [t for t in tech_keywords if t in desc_lower]
        if techs:
            criteria["technologies"] = techs

        # Parse seniority
        if "vp+" in desc_lower or "vp or above" in desc_lower or "director+" in desc_lower:
            criteria["min_seniority"] = "vp"
        elif "c-level" in desc_lower or "c-suite" in desc_lower:
            criteria["min_seniority"] = "c_level"

        # Parse funding
        funding_match = re.search(r'series\s*([a-e])', desc_lower)
        if funding_match:
            criteria["funding_stage"] = f"series_{funding_match.group(1)}"
        if "funded" in desc_lower:
            criteria["has_funding"] = True

        # Parse geography
        geo_keywords = {"us": "US", "usa": "US", "canada": "CA", "uk": "UK",
                       "europe": "EU", "north america": "NA", "apac": "APAC"}
        for kw, code in geo_keywords.items():
            if kw in desc_lower:
                criteria["geography"] = code
                break

        icp_id = f"icp_{len(self.icp_profiles) + 1}"
        self.icp_profiles[icp_id] = {
            "id": icp_id,
            "name": f"ICP from description",
            "description": description,
            "criteria": criteria,
            "created_from": "natural_language",
        }

        return {
            "icp_id": icp_id,
            "parsed_criteria": criteria,
            "original_description": description,
            "confidence": self._criteria_confidence(criteria),
        }

    def score_against_icp(self, record: dict, icp_id: str = None,
                          criteria: dict = None) -> dict:
        """Score a record against an ICP."""
        if icp_id and icp_id in self.icp_profiles:
            criteria = self.icp_profiles[icp_id]["criteria"]
        elif not criteria:
            return {"error": "No ICP specified"}

        score = 0.0
        max_score = 0.0
        matches = []
        mismatches = []

        # Check employees
        if "employees_min" in criteria or "employees_max" in criteria:
            max_score += 20
            emp = record.get("employees", record.get("employee_count", 0))
            try:
                emp = int(emp)
                in_range = True
                if "employees_min" in criteria and emp < criteria["employees_min"]:
                    in_range = False
                if "employees_max" in criteria and emp > criteria["employees_max"]:
                    in_range = False
                if in_range:
                    score += 20
                    matches.append("employee_count")
                else:
                    mismatches.append("employee_count")
            except (ValueError, TypeError):
                mismatches.append("employee_count (unknown)")

        # Check industry
        if "industries" in criteria:
            max_score += 20
            industry = str(record.get("industry", "")).lower()
            if any(ind in industry for ind in criteria["industries"]):
                score += 20
                matches.append("industry")
            else:
                mismatches.append("industry")

        # Check technology
        if "technologies" in criteria:
            max_score += 15
            tech = record.get("tech_stack", record.get("technologies", []))
            if isinstance(tech, str):
                tech = [tech]
            tech_lower = [t.lower() for t in tech]
            if any(t in tech_lower for t in criteria["technologies"]):
                score += 15
                matches.append("technology")
            else:
                mismatches.append("technology")

        # Check segment
        if "segment" in criteria:
            max_score += 15
            emp = record.get("employees", 0)
            try:
                emp = int(emp)
                segment = "enterprise" if emp > 1000 else "mid_market" if emp > 100 else "smb" if emp > 10 else "startup"
                if segment == criteria["segment"]:
                    score += 15
                    matches.append("segment")
                else:
                    mismatches.append("segment")
            except (ValueError, TypeError):
                pass

        # Check geography
        if "geography" in criteria:
            max_score += 10
            country = str(record.get("country", "")).upper()
            if criteria["geography"] in country or country == criteria["geography"]:
                score += 10
                matches.append("geography")
            else:
                mismatches.append("geography")

        # Check funding
        if "has_funding" in criteria:
            max_score += 10
            if record.get("funding_stage") or record.get("funding"):
                score += 10
                matches.append("has_funding")
            else:
                mismatches.append("has_funding")

        # Normalize
        fit_pct = round(score / max(max_score, 1) * 100, 1)
        tier = "A" if fit_pct >= 80 else "B" if fit_pct >= 60 else "C" if fit_pct >= 40 else "D"

        return {
            "fit_score": fit_pct,
            "tier": tier,
            "score": score,
            "max_score": max_score,
            "matches": matches,
            "mismatches": mismatches,
            "criteria_evaluated": len(matches) + len(mismatches),
        }

    def list_profiles(self) -> list[dict]:
        return list(self.icp_profiles.values())

    def get_profile(self, icp_id: str) -> dict | None:
        return self.icp_profiles.get(icp_id)

    def get_stats(self) -> dict:
        return {
            "total_profiles": len(self.icp_profiles),
            "analyses_run": len(self.analysis_history),
        }

    def _analyze_dimension(self, col: str, won_df: pd.DataFrame,
                           lost_df: pd.DataFrame) -> dict | None:
        """Analyze a single dimension for ICP relevance."""
        if col not in won_df.columns:
            return None

        won_series = won_df[col].dropna()
        lost_series = lost_df[col].dropna() if len(lost_df) > 0 else pd.Series(dtype=object)

        if len(won_series) == 0:
            return None

        # Numeric column
        if pd.api.types.is_numeric_dtype(won_series):
            return {
                "type": "numeric",
                "won_mean": round(float(won_series.mean()), 2),
                "won_median": round(float(won_series.median()), 2),
                "lost_mean": round(float(lost_series.mean()), 2) if len(lost_series) > 0 else None,
                "ideal_range": [round(float(won_series.quantile(0.25)), 2),
                               round(float(won_series.quantile(0.75)), 2)],
            }

        # Categorical column
        won_top = won_series.value_counts().head(5).to_dict()
        return {
            "type": "categorical",
            "top_values_won": won_top,
            "unique_values": int(won_series.nunique()),
        }

    def _generate_icp(self, analysis: dict) -> dict:
        """Generate ICP from analysis results."""
        criteria = {}
        for dim_name, dim_data in analysis.get("dimensions", {}).items():
            if dim_data.get("type") == "numeric" and dim_data.get("ideal_range"):
                criteria[dim_name] = {
                    "min": dim_data["ideal_range"][0],
                    "max": dim_data["ideal_range"][1],
                }
            elif dim_data.get("type") == "categorical" and dim_data.get("top_values_won"):
                top_vals = list(dim_data["top_values_won"].keys())[:3]
                criteria[dim_name] = {"preferred_values": top_vals}

        return {
            "criteria": criteria,
            "win_rate": analysis["win_rate"],
            "based_on_records": analysis["won_count"],
        }

    def _criteria_confidence(self, criteria: dict) -> float:
        """Score confidence in parsed criteria."""
        if not criteria:
            return 0.0
        return round(min(len(criteria) / 5.0, 1.0), 2)
