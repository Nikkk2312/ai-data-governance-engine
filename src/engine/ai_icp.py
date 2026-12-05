"""ICP (Ideal Customer Profile) definition by keyword rules and plain statistics.

No model is called here. A text description is read with fixed keyword and
pattern rules, winner analysis is counts, means and quartiles of the rows
marked as won, and scoring adds fixed points per criterion that matches.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import is_filled, seniority_key, text
from engine.title_standardization import classify_title, has_keyword
from engine.tld_country import country_code

PARSE_NOTE = "Criteria were read from the text with fixed keyword rules. No model was used."
CONFIDENCE_BASIS = "Number of criteria types found, out of 5. It is not a measured accuracy."

_WON_WORDS = {"won", "closed_won", "customer", "converted", "1", "true"}
_NO_FUNDING_WORDS = {"none", "no", "false", "0", "n/a", "na", "bootstrapped", "unfunded", "self_funded"}

# A hyphen, the two long dashes people paste from documents (U+2013, U+2014), or the word "to".
_RANGE_SEP = "(?:-|" + chr(0x2013) + "|" + chr(0x2014) + "|to)"
_SENIORITY_RANK = {"junior": 0, "mid": 1, "senior": 2, "manager": 3, "director": 4, "vp": 5, "c_level": 6}

_INDUSTRY_KEYWORDS = ["saas", "fintech", "healthcare", "ecommerce", "e-commerce",
                      "manufacturing", "retail", "technology", "finance", "education"]
_TECH_KEYWORDS = ["hubspot", "salesforce", "marketo", "pardot", "outreach",
                  "salesloft", "gong", "drift", "intercom"]

# Region codes used in criteria, as sets of ISO country codes.
_EUROPE = {
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT",
    "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
    "GB", "CH", "NO", "IS", "LI",
}
_REGIONS = {
    "US": {"US"},
    "CA": {"CA"},
    "UK": {"GB"},
    "EU": _EUROPE,
    "NA": {"US", "CA", "MX"},
    "APAC": {"AU", "NZ", "JP", "KR", "CN", "HK", "TW", "SG", "MY", "TH", "VN", "PH", "ID", "IN"},
}


def _to_number(value) -> float | None:
    """Read a count or an amount: 250, "1,200", "$5M", "51-200" (midpoint). Missing gives None."""
    if not is_filled(value) or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).strip().lower().replace(",", "").replace("$", "")
    try:
        number = float(cleaned)
        return number if number == number else None
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*([kmb])?", cleaned)
    numbers = []
    for digits, unit in parts[:2]:
        numbers.append(float(digits) * {"k": 1e3, "m": 1e6, "b": 1e9}.get(unit, 1))
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _first(record: dict, keys: tuple):
    """First filled value of the record under any of the given keys."""
    for key in keys:
        value = record.get(key)
        if isinstance(value, (list, tuple, set)):
            if value:
                return value
        elif is_filled(value):
            return value
    return None


def _is_won(value) -> bool:
    """True for an outcome that means won: "won", "Closed Won", "customer", True, 1 or 1.0."""
    if not is_filled(value):
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value) == 1.0
    key = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    if key in _WON_WORDS:
        return True
    try:
        return float(key) == 1.0
    except ValueError:
        return False


def _stage_key(value) -> str:
    """One spelling for funding stages: "Series B" and "series-b" both give "series_b"."""
    return re.sub(r"[^a-z0-9]+", "_", text(value).lower()).strip("_")


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _parse_geographies(description: str) -> list[str]:
    """Region codes named in the text, as whole words only.

    "US" counts in capitals ("US", "U.S.", "USA"), spelled out, or in a
    phrase such as "in the us" or "us-based". The letters "us" inside
    "business" or "using" do not count.
    """
    lower = description.lower()
    found = []

    us = (
        re.search(r"(?<![A-Za-z])(?:USA|US|U\.S\.A\.|U\.S\.)(?![A-Za-z])", description)
        or re.search(r"\bunited states\b|\busa\b", lower)
        or re.search(r"\b(?:in|across|within|from) the us\b|\bus[- ](?:based|only|market|companies)\b", lower)
    )
    if us:
        found.append("US")
    if re.search(r"\bcanad(?:a|ian)\b", lower):
        found.append("CA")
    if re.search(r"\buk\b|\bunited kingdom\b|\bbritain\b|\bbritish\b", lower):
        found.append("UK")
    if re.search(r"\beurope(?:an)?\b", lower) or re.search(r"(?<![A-Za-z])EU(?![A-Za-z])", description):
        found.append("EU")
    if re.search(r"\bnorth america(?:n)?\b", lower):
        found.append("NA")
    if re.search(r"\bapac\b|\basia[- ]pacific\b", lower):
        found.append("APAC")
    return found


def _geography_matches(wanted, country) -> bool:
    """True when the record's country lies in the wanted region or is the wanted country."""
    code = country_code(country)
    wanted_text = text(wanted)
    region = _REGIONS.get(wanted_text.upper())
    if region is not None:
        return code in region
    wanted_code = country_code(wanted_text)
    if wanted_code and code:
        return wanted_code == code
    return bool(wanted_text) and wanted_text.lower() == text(country).lower()


class AICPDefinition:
    """Builds ICP criteria from won records or from a text description, and scores records.

    Rule based: keyword parsing and simple statistics, no model.
    """

    def __init__(self):
        self.icp_profiles: dict[str, dict] = {}
        self.analysis_history: list[dict] = []

    def analyze_winners(self, df: pd.DataFrame, outcome_col: str = "status") -> dict:
        """Describe the won records: counts, means and quartiles per column.

        A row is won when its outcome says so ("won", "closed-won",
        "customer", "converted", True or 1). Every other row, blank outcomes
        included, counts as not won.
        """
        if outcome_col not in df.columns:
            return {"error": f"Outcome column '{outcome_col}' not found"}

        df = df.copy()

        # Identify won records
        won_mask = df[outcome_col].map(_is_won).to_numpy(dtype=bool)

        if won_mask.sum() == 0:
            return {"error": "No won/converted records found"}

        won_df = df[won_mask]
        lost_df = df[~won_mask]

        # Analyze key dimensions
        analysis = {
            "total_records": len(df),
            "won_count": len(won_df),
            "lost_count": len(lost_df),
            "blank_outcome_count": int((~df[outcome_col].map(is_filled)).sum()),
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
        """Read an ICP description into structured criteria with keyword rules.

        Example: "Mid-market SaaS companies, 50-500 employees, Series A-C,
                  using HubSpot or Salesforce, VP+ decision makers"

        Only the patterns coded here are understood. Words are matched whole,
        so "using" or "business" do not set a geography.
        """
        description = text(description)
        criteria = {}

        desc_lower = description.lower()

        # Parse employee count
        emp_match = re.search(rf'(\d[\d,]*)\s*{_RANGE_SEP}\s*(\d[\d,]*)\s*employees?', desc_lower)
        if emp_match:
            criteria["employees_min"] = int(emp_match.group(1).replace(",", ""))
            criteria["employees_max"] = int(emp_match.group(2).replace(",", ""))

        # Parse revenue
        rev_match = re.search(
            rf'\$\s*(\d+(?:\.\d+)?)\s*([kmb])?\s*{_RANGE_SEP}\s*\$?\s*(\d+(?:\.\d+)?)\s*([kmb])\b', desc_lower)
        if rev_match:
            multipliers = {"k": 1000, "m": 1000000, "b": 1000000000}
            high_unit = rev_match.group(4)
            low_unit = rev_match.group(2) or high_unit
            criteria["revenue_min"] = int(float(rev_match.group(1)) * multipliers[low_unit])
            criteria["revenue_max"] = int(float(rev_match.group(3)) * multipliers[high_unit])

        # Parse company size segment
        if has_keyword(desc_lower, ["enterprise", "enterprises"]):
            criteria["segment"] = "enterprise"
        elif has_keyword(desc_lower, ["mid-market", "midmarket", "mid market"]):
            criteria["segment"] = "mid_market"
        elif has_keyword(desc_lower, ["smb", "smbs", "small"]):
            criteria["segment"] = "smb"
        elif has_keyword(desc_lower, ["startup", "startups", "start-up", "start-ups"]):
            criteria["segment"] = "startup"

        # Parse industries (the word may carry an ending: "retailers")
        industries = [ind for ind in _INDUSTRY_KEYWORDS
                      if re.search(rf"(?<![a-z0-9]){re.escape(ind)}", desc_lower)]
        if industries:
            criteria["industries"] = industries

        # Parse technologies
        techs = [t for t in _TECH_KEYWORDS if has_keyword(desc_lower, [t])]
        if techs:
            criteria["technologies"] = techs

        # Parse seniority: "director+" means director and above
        if "director+" in desc_lower or "director or above" in desc_lower:
            criteria["min_seniority"] = "director"
        elif "vp+" in desc_lower or "vp or above" in desc_lower:
            criteria["min_seniority"] = "vp"
        elif "c-level" in desc_lower or "c-suite" in desc_lower:
            criteria["min_seniority"] = "c_level"

        # Parse funding: "Series B", or a span such as "Series A-C"
        funding_match = re.search(rf'series\s*([a-e])(?:\s*{_RANGE_SEP}\s*([a-e]))?(?![a-z])', desc_lower)
        if funding_match:
            first = funding_match.group(1)
            last = funding_match.group(2) or first
            if last < first:
                first, last = last, first
            criteria["funding_stage"] = f"series_{first}"
            criteria["funding_stages"] = [f"series_{chr(c)}" for c in range(ord(first), ord(last) + 1)]
        if has_keyword(desc_lower, ["funded"]):
            criteria["has_funding"] = True

        # Parse geography
        geographies = _parse_geographies(description)
        if geographies:
            criteria["geography"] = geographies[0]
            if len(geographies) > 1:
                criteria["geographies"] = geographies

        number = len(self.icp_profiles) + 1
        while f"icp_{number}" in self.icp_profiles:
            number += 1
        icp_id = f"icp_{number}"
        self.icp_profiles[icp_id] = {
            "id": icp_id,
            "name": "ICP from description",
            "description": description,
            "criteria": criteria,
            "created_from": "natural_language",
        }

        return {
            "icp_id": icp_id,
            "parsed_criteria": criteria,
            "original_description": description,
            "confidence": self._criteria_confidence(criteria),
            "confidence_basis": CONFIDENCE_BASIS,
            "method": "keyword_rules",
            "note": PARSE_NOTE,
        }

    def score_against_icp(self, record: dict, icp_id: str = None,
                          criteria: dict = None) -> dict:
        """Score a record against an ICP: fixed points for each criterion that matches.

        A criterion whose value is missing on the record counts as a
        mismatch and is listed as "(unknown)".
        """
        if icp_id and icp_id in self.icp_profiles:
            criteria = self.icp_profiles[icp_id]["criteria"]
        elif not criteria:
            if icp_id:
                return {"error": f"Unknown ICP: {icp_id}"}
            return {"error": "No ICP specified"}

        record = record or {}
        score = 0.0
        max_score = 0.0
        matches = []
        mismatches = []

        def check(name: str, points: float, outcome: bool | None) -> None:
            """Record one criterion: True is a match, False a mismatch, None unknown."""
            nonlocal score, max_score
            max_score += points
            if outcome is True:
                score += points
                matches.append(name)
            elif outcome is None:
                mismatches.append(f"{name} (unknown)")
            else:
                mismatches.append(name)

        employees = _to_number(_first(record, ("employees", "employee_count", "num_employees", "headcount")))

        # Check employees
        if "employees_min" in criteria or "employees_max" in criteria:
            low = _to_number(criteria.get("employees_min"))
            high = _to_number(criteria.get("employees_max"))
            if employees is None:
                check("employee_count", 20, None)
            else:
                check("employee_count", 20,
                      (low is None or employees >= low) and (high is None or employees <= high))

        # Check industry
        if "industries" in criteria:
            industry = text(_first(record, ("industry", "sector"))).lower()
            wanted = [text(ind).lower() for ind in _as_list(criteria["industries"]) if text(ind)]
            check("industry", 20, any(ind in industry for ind in wanted) if industry else None)

        # Check technology
        if "technologies" in criteria:
            tech = _first(record, ("tech_stack", "technologies"))
            if isinstance(tech, str):
                tech = re.split(r"[,;|/]", tech)
            tools = [text(t).lower() for t in _as_list(tech) if text(t)]
            wanted = [text(t).lower() for t in _as_list(criteria["technologies"]) if text(t)]
            check("technology", 15, any(w in tool for w in wanted for tool in tools))

        # Check segment
        if "segment" in criteria:
            if employees is None:
                check("segment", 15, None)
            else:
                segment = ("enterprise" if employees > 1000 else "mid_market" if employees > 100
                           else "smb" if employees > 10 else "startup")
                check("segment", 15, segment == criteria["segment"])

        # Check revenue
        if "revenue_min" in criteria or "revenue_max" in criteria:
            revenue = _to_number(_first(record, ("revenue", "annual_revenue", "arr")))
            low = _to_number(criteria.get("revenue_min"))
            high = _to_number(criteria.get("revenue_max"))
            if revenue is None:
                check("revenue", 15, None)
            else:
                check("revenue", 15, (low is None or revenue >= low) and (high is None or revenue <= high))

        # Check seniority
        if "min_seniority" in criteria:
            wanted_rank = _SENIORITY_RANK.get(seniority_key(criteria["min_seniority"]))
            level = seniority_key(_first(record, ("seniority", "title_seniority", "seniority_level")))
            if level not in _SENIORITY_RANK:
                level = classify_title(text(_first(record, ("title", "job_title", "position")))).get("seniority")
            if wanted_rank is None or level not in _SENIORITY_RANK:
                check("seniority", 15, None)
            else:
                check("seniority", 15, _SENIORITY_RANK[level] >= wanted_rank)

        # Check geography
        if "geography" in criteria or "geographies" in criteria:
            country = _first(record, ("country", "country_code", "hq_country"))
            wanted = _as_list(criteria.get("geographies")) or _as_list(criteria.get("geography"))
            if country is None:
                check("geography", 10, None)
            else:
                check("geography", 10, any(_geography_matches(w, country) for w in wanted))

        # Check funding stage
        if "funding_stage" in criteria or "funding_stages" in criteria:
            stage = _stage_key(_first(record, ("funding_stage", "funding_round", "funding")))
            wanted = _as_list(criteria.get("funding_stages")) or _as_list(criteria.get("funding_stage"))
            wanted = {_stage_key(w) for w in wanted}
            check("funding_stage", 10, stage in wanted if stage else None)

        # Check funding
        if "has_funding" in criteria:
            funding = _first(record, ("funding_stage", "funding"))
            funded = funding is not None and _stage_key(funding) not in _NO_FUNDING_WORDS
            check("has_funding", 10, funded)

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
        """Summarise one column over the won rows. Yes/no columns are counted, not averaged."""
        if col not in won_df.columns:
            return None

        won_series = won_df[col].dropna()
        lost_series = lost_df[col].dropna() if len(lost_df) > 0 else pd.Series(dtype=object)

        if len(won_series) == 0:
            return None

        # Numeric column
        if pd.api.types.is_numeric_dtype(won_series) and not pd.api.types.is_bool_dtype(won_series):
            return {
                "type": "numeric",
                "won_mean": round(float(won_series.mean()), 2),
                "won_median": round(float(won_series.median()), 2),
                "lost_mean": round(float(lost_series.mean()), 2) if len(lost_series) > 0 else None,
                "ideal_range": [round(float(won_series.quantile(0.25)), 2),
                               round(float(won_series.quantile(0.75)), 2)],
            }

        # Categorical column
        try:
            counts = won_series.value_counts()
        except TypeError:  # values that cannot be hashed, such as lists
            counts = won_series.map(str).value_counts()
        won_top = {(k.item() if hasattr(k, "item") else k): int(v) for k, v in counts.head(5).items()}
        return {
            "type": "categorical",
            "top_values_won": won_top,
            "unique_values": int(len(counts)),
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
        """Share of 5 criteria types found by the keyword rules (not a measured accuracy)."""
        if not criteria:
            return 0.0
        return round(min(len(criteria) / 5.0, 1.0), 2)
