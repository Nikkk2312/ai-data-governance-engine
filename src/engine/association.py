"""Association management: link contacts to companies in bulk.

A contact is linked to a company by its email domain, or by a fuzzy match
on the company name. A blank company name never matches anything.
"""

from __future__ import annotations

import re
from datetime import datetime
from numbers import Integral

import pandas as pd
from rapidfuzz import fuzz

from engine import columns as cols

FREE_PROVIDERS = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
                  "mail.com", "protonmail.com", "icloud.com", "zoho.com"}


def _label(value):
    """An index label that is safe to store: whole numbers as int, everything else as text."""
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return str(value)


def _email_domain(value) -> str:
    email = cols.text(value).lower()
    if "@" not in email:
        return ""
    return email.rsplit("@", 1)[1].strip()


def _domain_of(value) -> str:
    """A bare domain from a domain or website cell: no scheme, no "www.", no path."""
    domain = cols.text(value).lower()
    domain = re.sub(r"^[a-z][a-z0-9+.-]*://", "", domain)
    domain = re.split(r"[/?#]", domain, maxsplit=1)[0]
    return domain[4:] if domain.startswith("www.") else domain


def _first(found: list):
    return found[0] if found else None


def _exact(df: pd.DataFrame, name: str):
    for col in df.columns:
        if str(col).lower() == name:
            return col
    return None


class AssociationManager:
    """Manages relationships between contacts and companies (lead-to-account linking)."""

    def __init__(self, match_threshold: float = 80):
        self.match_threshold = match_threshold
        self.associations: list[dict] = []

    def associate_contacts_to_companies(
        self, contacts_df: pd.DataFrame, companies_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict]:
        """Match contacts to companies using email domain and company name fuzzy matching.

        "associated_company_id" holds the index label of the matched row in
        ``companies_df``. "by_method" in the report counts this run only.
        """
        contacts_df = contacts_df.copy()

        # Find relevant columns
        email_col = cols.primary_email_column(contacts_df)
        contact_company_col = _first(cols.company_columns(contacts_df))
        company_name_col = _first(cols.company_columns(companies_df)) or _exact(companies_df, "name")
        company_domain_col = _first(cols.website_columns(companies_df))

        if not email_col and not contact_company_col:
            return contacts_df, {"error": "No email or company column in contacts"}

        if not company_name_col:
            return contacts_df, {"error": "No company/name column in companies DataFrame"}

        # Read the companies once
        company_labels = list(companies_df.index)
        domain_to_company = {}
        if company_domain_col:
            for label, value in zip(company_labels, companies_df[company_domain_col]):
                domain = _domain_of(value)
                if domain:
                    domain_to_company.setdefault(domain, label)
        company_names = [(label, cols.text(value).lower())
                         for label, value in zip(company_labels, companies_df[company_name_col])]
        company_names = [(label, name) for label, name in company_names if name]

        name_matches: dict[str, tuple] = {}

        def best_name_match(contact_company: str) -> tuple:
            if contact_company not in name_matches:
                best, best_score = None, 0.0
                for label, name in company_names:
                    score = fuzz.ratio(contact_company, name)
                    if score >= self.match_threshold and score > best_score:
                        best, best_score = label, score
                name_matches[contact_company] = (best, best_score / 100)
            return name_matches[contact_company]

        emails = contacts_df[email_col].tolist() if email_col else [None] * len(contacts_df)
        companies = (contacts_df[contact_company_col].tolist() if contact_company_col
                     else [None] * len(contacts_df))

        company_ids, methods, confidences = [], [], []
        run_counts = {"domain_match": 0, "name_fuzzy": 0}

        for contact_label, email, company in zip(contacts_df.index, emails, companies):
            best_match = None
            best_confidence = 0.0
            method = None

            # Try domain matching first
            domain = _email_domain(email)
            if domain and domain in domain_to_company:
                best_match = domain_to_company[domain]
                best_confidence = 0.95
                method = "domain_match"

            # Try company name fuzzy matching. A blank company never matches.
            if best_match is None:
                contact_company = cols.text(company).lower()
                if contact_company:
                    best_match, best_confidence = best_name_match(contact_company)
                    if best_match is not None:
                        method = "name_fuzzy"

            if best_match is None:
                company_ids.append(None)
                methods.append(None)
                confidences.append(None)
                continue

            company_ids.append(_label(best_match))
            methods.append(method)
            confidences.append(round(best_confidence, 3))
            run_counts[method] += 1
            self.associations.append({
                "contact_idx": _label(contact_label),
                "company_idx": _label(best_match),
                "method": method,
                "confidence": round(best_confidence, 3),
                "timestamp": datetime.now().isoformat(),
            })

        contacts_df["associated_company_id"] = pd.Series(company_ids, index=contacts_df.index, dtype=object)
        contacts_df["association_method"] = pd.Series(methods, index=contacts_df.index, dtype=object)
        contacts_df["association_confidence"] = pd.Series(confidences, index=contacts_df.index, dtype=object)

        matched = sum(run_counts.values())
        report = {
            "total_contacts": len(contacts_df),
            "matched": matched,
            "unmatched": len(contacts_df) - matched,
            "match_rate": round(matched / len(contacts_df), 3) if len(contacts_df) > 0 else 0,
            "by_method": run_counts,
        }

        return contacts_df, report

    def auto_associate_by_domain(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Group contacts by email domain to identify company associations."""
        df = df.copy()

        email_col = cols.primary_email_column(df)
        if not email_col:
            return df, {"error": "No email column found"}

        # Extract domains, skipping free email providers
        groups = []
        for value in df[email_col]:
            domain = _email_domain(value)
            groups.append(domain if domain and domain not in FREE_PROVIDERS else None)

        df["company_group"] = pd.Series(groups, index=df.index, dtype=object)

        # Count per domain
        domain_counts = df["company_group"].value_counts()
        df["domain_contact_count"] = df["company_group"].map(domain_counts)

        report = {
            "domains_identified": int(domain_counts.shape[0]),
            "contacts_grouped": int(df["company_group"].notna().sum()),
            "largest_groups": {str(k): int(v) for k, v in domain_counts.head(10).items()},
        }

        return df, report

    def get_associations(self, limit: int = 50) -> list[dict]:
        """Get recent associations."""
        return self.associations[-limit:]

    def get_stats(self) -> dict:
        """Counts over every run of this manager."""
        return {
            "total_associations": len(self.associations),
            "by_method": {
                "domain_match": sum(1 for a in self.associations if a["method"] == "domain_match"),
                "name_fuzzy": sum(1 for a in self.associations if a["method"] == "name_fuzzy"),
            },
        }

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """The column for a keyword: the exact name first, then the first name that contains it."""
        keyword = str(keyword).lower()
        exact = _exact(df, keyword)
        if exact is not None:
            return exact
        for col in df.columns:
            if keyword in str(col).lower():
                return col
        return None
