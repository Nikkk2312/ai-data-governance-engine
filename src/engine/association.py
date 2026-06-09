"""Association management — link contacts to companies, deals to accounts in bulk."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from rapidfuzz import fuzz


class AssociationManager:
    """Manages relationships between contacts and companies (lead-to-account linking)."""

    def __init__(self, match_threshold: float = 80):
        self.match_threshold = match_threshold
        self.associations: list[dict] = []

    def associate_contacts_to_companies(
        self, contacts_df: pd.DataFrame, companies_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, dict]:
        """Match contacts to companies using email domain and company name fuzzy matching."""
        contacts_df = contacts_df.copy()

        # Find relevant columns
        email_col = self._find_col(contacts_df, "email")
        contact_company_col = self._find_col(contacts_df, "company")
        company_name_col = self._find_col(companies_df, "company") or self._find_col(companies_df, "name")
        company_domain_col = self._find_col(companies_df, "domain")

        if not email_col and not contact_company_col:
            return contacts_df, {"error": "No email or company column in contacts"}

        if not company_name_col:
            return contacts_df, {"error": "No company/name column in companies DataFrame"}

        matched = 0
        unmatched = 0

        contacts_df["associated_company_id"] = None
        contacts_df["association_method"] = None
        contacts_df["association_confidence"] = None

        for idx, contact in contacts_df.iterrows():
            best_match = None
            best_confidence = 0
            method = None

            # Try domain matching first
            if email_col and company_domain_col:
                email = str(contact.get(email_col, ""))
                if "@" in email:
                    domain = email.split("@")[-1].lower().strip()
                    for cidx, company in companies_df.iterrows():
                        comp_domain = str(company.get(company_domain_col, "")).lower().strip()
                        if comp_domain and domain == comp_domain:
                            best_match = cidx
                            best_confidence = 0.95
                            method = "domain_match"
                            break

            # Try company name fuzzy matching
            if best_match is None and contact_company_col and company_name_col:
                contact_company = str(contact.get(contact_company_col, "")).lower().strip()
                if contact_company:
                    for cidx, company in companies_df.iterrows():
                        comp_name = str(company.get(company_name_col, "")).lower().strip()
                        if comp_name:
                            score = fuzz.ratio(contact_company, comp_name)
                            if score >= self.match_threshold and score > best_confidence * 100:
                                best_match = cidx
                                best_confidence = score / 100
                                method = "name_fuzzy"

            if best_match is not None:
                contacts_df.at[idx, "associated_company_id"] = int(best_match)
                contacts_df.at[idx, "association_method"] = method
                contacts_df.at[idx, "association_confidence"] = round(best_confidence, 3)
                matched += 1

                self.associations.append({
                    "contact_idx": int(idx),
                    "company_idx": int(best_match),
                    "method": method,
                    "confidence": round(best_confidence, 3),
                    "timestamp": datetime.now().isoformat(),
                })
            else:
                unmatched += 1

        report = {
            "total_contacts": len(contacts_df),
            "matched": matched,
            "unmatched": unmatched,
            "match_rate": round(matched / len(contacts_df), 3) if len(contacts_df) > 0 else 0,
            "by_method": {
                "domain_match": sum(1 for a in self.associations if a["method"] == "domain_match"),
                "name_fuzzy": sum(1 for a in self.associations if a["method"] == "name_fuzzy"),
            },
        }

        return contacts_df, report

    def auto_associate_by_domain(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Group contacts by email domain to identify company associations."""
        df = df.copy()

        email_col = self._find_col(df, "email")
        if not email_col:
            return df, {"error": "No email column found"}

        # Extract domains
        df["_domain"] = df[email_col].apply(
            lambda e: str(e).split("@")[-1].lower().strip() if pd.notna(e) and "@" in str(e) else None
        )

        # Skip free email providers
        free_providers = {"gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
                         "mail.com", "protonmail.com", "icloud.com", "zoho.com"}

        df["company_group"] = df["_domain"].apply(
            lambda d: d if d and d not in free_providers else None
        )

        # Count per domain
        domain_counts = df["company_group"].value_counts()
        df["domain_contact_count"] = df["company_group"].map(domain_counts)

        df.drop(columns=["_domain"], inplace=True)

        report = {
            "domains_identified": int(domain_counts.shape[0]),
            "contacts_grouped": int(df["company_group"].notna().sum()),
            "largest_groups": domain_counts.head(10).to_dict(),
        }

        return df, report

    def get_associations(self, limit: int = 50) -> list[dict]:
        """Get recent associations."""
        return self.associations[-limit:]

    def get_stats(self) -> dict:
        return {
            "total_associations": len(self.associations),
            "by_method": {
                "domain_match": sum(1 for a in self.associations if a["method"] == "domain_match"),
                "name_fuzzy": sum(1 for a in self.associations if a["method"] == "name_fuzzy"),
            },
        }

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None
