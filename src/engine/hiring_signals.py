"""Hiring signal detection: read signals from job postings the caller records.

Nothing is fetched here. Postings are passed in, classified by keywords in the
job title, and counted per company and department.
"""

from __future__ import annotations

import re
from datetime import datetime
from collections import defaultdict

from engine.columns import seniority_key, text
from engine.title_standardization import classify_title


# Department categories and their associated keywords. Keywords match as whole
# words or phrases, and the longest match decides ("data engineer" beats "engineer").
DEPARTMENT_KEYWORDS = {
    "engineering": ["software", "engineer", "engineering", "developer", "devops", "sre", "platform", "backend",
                    "frontend", "fullstack", "full stack"],
    "data": ["data", "analytics", "ml", "machine learning", "ai", "data science", "data engineer",
             "data scientist", "machine learning engineer"],
    "sales": ["sales", "account executive", "sdr", "bdr", "revenue", "business development"],
    "marketing": ["marketing", "demand gen", "content", "seo", "growth", "brand"],
    "product": ["product manager", "product designer", "ux", "ui", "product owner"],
    "security": ["security", "infosec", "cybersecurity", "ciso", "penetration"],
    "finance": ["finance", "accounting", "accountant", "controller", "cfo", "financial"],
    "hr": ["people", "hr", "recruiting", "recruiter", "recruitment", "talent", "human resources"],
    "customer_success": ["customer success", "csm", "support", "implementation"],
    "legal": ["legal", "compliance", "counsel", "regulatory"],
}

_DEPARTMENT_PATTERNS = {
    dept: re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(k) for k in sorted(kws, key=len, reverse=True))
                     + r")(?![a-z0-9])")
    for dept, kws in DEPARTMENT_KEYWORDS.items()
}

LEADERSHIP_LEVELS = ("c_level", "vp", "director")

# Seniority indicators
SENIOR_KEYWORDS = ["vp", "vice president", "director", "head of", "chief", "senior", "lead", "principal", "staff"]


class HiringSignalDetector:
    """Detects buying signals from job posting / hiring activity data."""

    def __init__(self):
        self.company_postings: dict[str, list[dict]] = defaultdict(list)
        self.signals: list[dict] = []
        self.surge_thresholds = {
            "surge_count": 5,  # 5+ postings in same dept = surge
            "leadership_signal": True,  # Senior hire = signal
        }

    def record_posting(self, company: str, title: str, department: str = "",
                       location: str = "", posted_date: str = "") -> dict:
        """Record a job posting for a company."""
        company = text(company)
        title = text(title)
        classified_dept = text(department) or self._classify_department(title)
        seniority = self._detect_seniority(title)

        posting = {
            "company": company,
            "title": title,
            "department": classified_dept,
            "seniority": seniority,
            "location": location,
            "posted_date": posted_date or datetime.now().isoformat(),
            "recorded_at": datetime.now().isoformat(),
        }
        self.company_postings[company].append(posting)

        # Check for signals
        signals = self._check_signals(company, posting)
        self.signals.extend(signals)

        return {
            "posting": posting,
            "signals_generated": len(signals),
            "signals": signals,
        }

    def record_batch(self, postings: list[dict]) -> dict:
        """Record multiple job postings at once."""
        total_signals = []
        for p in postings:
            result = self.record_posting(
                company=p.get("company", ""),
                title=p.get("title", ""),
                department=p.get("department", ""),
                location=p.get("location", ""),
                posted_date=p.get("posted_date", ""),
            )
            total_signals.extend(result["signals"])

        return {
            "postings_recorded": len(postings),
            "signals_generated": len(total_signals),
            "signals": total_signals,
        }

    def get_company_analysis(self, company: str) -> dict:
        """Get hiring analysis for a company."""
        postings = self.company_postings.get(company, [])
        if not postings:
            return {"company": company, "postings": 0}

        dept_counts = defaultdict(int)
        seniority_counts = defaultdict(int)
        for p in postings:
            dept_counts[p["department"]] += 1
            seniority_counts[p["seniority"]] += 1

        # Detect surges
        surges = [dept for dept, count in dept_counts.items()
                  if count >= self.surge_thresholds["surge_count"]]

        return {
            "company": company,
            "total_postings": len(postings),
            "department_distribution": dict(dept_counts),
            "seniority_distribution": dict(seniority_counts),
            "hiring_surges": surges,
            # Leadership means C-level, VP or director. A "senior" engineer is not a leadership role.
            "has_leadership_hires": any(seniority_counts.get(level, 0) > 0 for level in LEADERSHIP_LEVELS),
            "buying_signal_strength": self._compute_signal_strength(postings),
        }

    def get_surge_companies(self) -> list[dict]:
        """Get companies with hiring surges (buying signals)."""
        surge_companies = []
        for company, postings in self.company_postings.items():
            dept_counts = defaultdict(int)
            for p in postings:
                dept_counts[p["department"]] += 1

            surges = {dept: count for dept, count in dept_counts.items()
                      if count >= self.surge_thresholds["surge_count"]}

            if surges:
                surge_companies.append({
                    "company": company,
                    "total_postings": len(postings),
                    "surging_departments": surges,
                    "signal_strength": self._compute_signal_strength(postings),
                })

        return sorted(surge_companies, key=lambda x: -x["signal_strength"])

    def get_signals(self, company: str = None, limit: int = 50) -> list[dict]:
        """Get hiring signals."""
        signals = self.signals
        if company:
            signals = [s for s in signals if s["company"] == company]
        return signals[-limit:]

    def get_stats(self) -> dict:
        return {
            "companies_tracked": len(self.company_postings),
            "total_postings": sum(len(p) for p in self.company_postings.values()),
            "total_signals": len(self.signals),
            "surge_companies": len(self.get_surge_companies()),
        }

    def _classify_department(self, title: str) -> str:
        """Classify job title into department. Whole-word matches only. The longest keyword wins."""
        lower = text(title).lower()
        best, best_len = "other", 0
        for dept, pattern in _DEPARTMENT_PATTERNS.items():
            for match in pattern.finditer(lower):
                if len(match.group(0)) > best_len:
                    best, best_len = dept, len(match.group(0))
        return best

    def _detect_seniority(self, title: str) -> str:
        """Detect seniority level from title, using the shared whole-word title classifier."""
        if not text(title):
            return "individual_contributor"
        level = seniority_key(classify_title(title)["seniority"])
        if level in ("c_level", "vp", "director", "senior", "manager"):
            return level
        return "individual_contributor"

    def _check_signals(self, company: str, posting: dict) -> list[dict]:
        """Check if a posting generates buying signals."""
        signals = []

        # Leadership hire signal
        if posting["seniority"] in ["c_level", "vp", "director"]:
            signals.append({
                "company": company,
                "signal_type": "leadership_hire",
                "description": f"Hiring {posting['seniority']} in {posting['department']}",
                "strength": 0.8 if posting["seniority"] == "c_level" else 0.6,
                "posting_title": posting["title"],
                "timestamp": datetime.now().isoformat(),
            })

        # Department surge signal
        dept_postings = [p for p in self.company_postings[company]
                        if p["department"] == posting["department"]]
        if len(dept_postings) >= self.surge_thresholds["surge_count"]:
            # Only signal once per threshold crossing
            if len(dept_postings) == self.surge_thresholds["surge_count"]:
                signals.append({
                    "company": company,
                    "signal_type": "hiring_surge",
                    "description": f"Hiring surge in {posting['department']} ({len(dept_postings)} roles)",
                    "strength": 0.9,
                    "department": posting["department"],
                    "count": len(dept_postings),
                    "timestamp": datetime.now().isoformat(),
                })

        return signals

    def _compute_signal_strength(self, postings: list[dict]) -> float:
        """Compute overall hiring signal strength for a company."""
        score = 0.0
        score += min(len(postings) * 0.1, 0.5)  # Volume

        # Senior hires
        senior = sum(1 for p in postings if p["seniority"] in ["c_level", "vp", "director"])
        score += min(senior * 0.15, 0.3)

        # Department diversity
        depts = set(p["department"] for p in postings)
        score += min(len(depts) * 0.05, 0.2)

        return round(min(score, 1.0), 2)
