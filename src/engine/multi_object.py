"""Multi-object data quality — clean across contacts + companies + deals together."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class MultiObjectCleaner:
    """Cross-object data quality — ensure consistency across related datasets."""

    def __init__(self):
        self.cleaning_log: list[dict] = []

    def cross_object_consistency(
        self, contacts_df: pd.DataFrame, companies_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Ensure contacts and companies data is consistent."""
        contacts_df = contacts_df.copy()
        companies_df = companies_df.copy()
        fixes = []

        # 1. Standardize company names across both
        contact_company_col = self._find_col(contacts_df, "company")
        company_name_col = self._find_col(companies_df, "company") or self._find_col(companies_df, "name")

        if contact_company_col and company_name_col:
            # Build canonical company name map from companies DataFrame
            canonical_names = {}
            for _, row in companies_df.iterrows():
                name = str(row.get(company_name_col, "")).strip()
                if name:
                    canonical_names[name.lower()] = name

            # Standardize contact company names to match canonical
            fixed_companies = 0
            for idx, row in contacts_df.iterrows():
                contact_company = str(row.get(contact_company_col, "")).strip()
                if contact_company and contact_company.lower() in canonical_names:
                    canonical = canonical_names[contact_company.lower()]
                    if contact_company != canonical:
                        contacts_df.at[idx, contact_company_col] = canonical
                        fixed_companies += 1

            if fixed_companies:
                fixes.append(f"Standardized {fixed_companies} company names in contacts")

        # 2. Sync country/industry from companies to contacts
        contact_country_col = self._find_col(contacts_df, "country")
        company_country_col = self._find_col(companies_df, "country")
        contact_domain_col = self._find_col(contacts_df, "domain")
        company_domain_col = self._find_col(companies_df, "domain")

        if (contact_country_col and company_country_col and
                contact_domain_col and company_domain_col):
            # Build domain -> country map from companies
            domain_country = {}
            for _, row in companies_df.iterrows():
                domain = str(row.get(company_domain_col, "")).lower().strip()
                country = row.get(company_country_col)
                if domain and pd.notna(country):
                    domain_country[domain] = country

            # Fill missing countries in contacts
            filled = 0
            for idx, row in contacts_df.iterrows():
                if pd.isna(row.get(contact_country_col)) or str(row.get(contact_country_col)).strip() == "":
                    domain = str(row.get(contact_domain_col, "")).lower().strip()
                    if domain in domain_country:
                        contacts_df.at[idx, contact_country_col] = domain_country[domain]
                        filled += 1

            if filled:
                fixes.append(f"Filled {filled} contact country values from company data")

        # 3. Detect orphaned contacts (company not in companies table)
        orphaned = 0
        if contact_company_col and company_name_col:
            company_names_set = set(
                str(row.get(company_name_col, "")).lower().strip()
                for _, row in companies_df.iterrows()
            )
            for _, row in contacts_df.iterrows():
                contact_company = str(row.get(contact_company_col, "")).lower().strip()
                if contact_company and contact_company not in company_names_set:
                    orphaned += 1

        report = {
            "fixes_applied": fixes,
            "orphaned_contacts": orphaned,
            "contacts_processed": len(contacts_df),
            "companies_processed": len(companies_df),
            "timestamp": datetime.now().isoformat(),
        }

        self.cleaning_log.append(report)
        return contacts_df, companies_df, report

    def deduplicate_across_objects(
        self, df_a: pd.DataFrame, df_b: pd.DataFrame, match_field: str = "email"
    ) -> dict:
        """Find records that exist in both datasets (cross-object duplicates)."""
        col_a = self._find_col(df_a, match_field)
        col_b = self._find_col(df_b, match_field)

        if not col_a or not col_b:
            return {"error": f"Could not find '{match_field}' column in one or both datasets"}

        values_a = set(df_a[col_a].dropna().astype(str).str.lower().str.strip())
        values_b = set(df_b[col_b].dropna().astype(str).str.lower().str.strip())

        overlap = values_a & values_b

        return {
            "match_field": match_field,
            "dataset_a_records": len(df_a),
            "dataset_b_records": len(df_b),
            "overlapping_records": len(overlap),
            "overlap_rate_a": round(len(overlap) / len(values_a), 3) if values_a else 0,
            "overlap_rate_b": round(len(overlap) / len(values_b), 3) if values_b else 0,
            "sample_overlaps": list(overlap)[:10],
        }

    def validate_references(self, df: pd.DataFrame, reference_df: pd.DataFrame,
                           field: str, reference_field: str) -> dict:
        """Validate that field values in df exist in reference_df (referential integrity)."""
        col = self._find_col(df, field)
        ref_col = self._find_col(reference_df, reference_field)

        if not col or not ref_col:
            return {"error": "Column not found"}

        valid_values = set(reference_df[ref_col].dropna().astype(str).str.lower().str.strip())
        df_values = df[col].dropna().astype(str).str.lower().str.strip()

        invalid_mask = ~df_values.isin(valid_values)
        invalid_count = int(invalid_mask.sum())
        invalid_samples = df_values[invalid_mask].head(10).tolist()

        return {
            "field_checked": col,
            "reference_field": ref_col,
            "total_records": len(df),
            "valid_references": len(df) - invalid_count,
            "invalid_references": invalid_count,
            "integrity_rate": round(1 - invalid_count / len(df), 3) if len(df) > 0 else 1,
            "invalid_samples": invalid_samples,
        }

    def get_cleaning_log(self) -> list[dict]:
        return self.cleaning_log

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        for col in df.columns:
            if keyword in col.lower():
                return col
        return None
