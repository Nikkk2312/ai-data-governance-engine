"""Multi-object data quality: clean across contacts, companies and deals together."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import (
    company_columns, country_columns, is_derived, is_filled, primary_email_column, text,
    title_column, website_columns,
)


def _key(value) -> str:
    """A cell as lower-case text for matching. A missing cell gives "", never "nan"."""
    return text(value).lower()


def _set_text(df: pd.DataFrame, position: int, column, value) -> None:
    """Write one text cell by row position. A numeric (all-empty) column is widened first."""
    if not (pd.api.types.is_object_dtype(df[column].dtype) or pd.api.types.is_string_dtype(df[column].dtype)):
        df[column] = df[column].astype(object)
    df.iat[position, df.columns.get_loc(column)] = value


class MultiObjectCleaner:
    """Cross-object data quality: keeps related datasets consistent with each other."""

    def __init__(self):
        self.cleaning_log: list[dict] = []

    def cross_object_consistency(
        self, contacts_df: pd.DataFrame, companies_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Ensure contacts and companies data is consistent.

        Rows are matched on real values only. Two empty cells are never a match.
        """
        contacts_df = contacts_df.copy()
        companies_df = companies_df.copy()
        fixes = []

        # 1. Standardize company names across both
        contact_company_col = self._find_col(contacts_df, "company")
        company_name_col = self._find_col(companies_df, "company") or self._find_col(companies_df, "name")

        canonical_names = {}
        if contact_company_col and company_name_col:
            # Build canonical company name map from companies DataFrame
            for name in companies_df[company_name_col].tolist():
                if is_filled(name):
                    canonical_names.setdefault(_key(name), text(name))

            # Standardize contact company names to match canonical
            fixed_companies = 0
            for position, raw in enumerate(contacts_df[contact_company_col].tolist()):
                contact_company = text(raw)
                canonical = canonical_names.get(contact_company.lower()) if contact_company else None
                if canonical and contact_company != canonical:
                    _set_text(contacts_df, position, contact_company_col, canonical)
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
            # Build domain -> country map from companies (rows with no domain are left out)
            domain_country = {}
            for domain, country in zip(companies_df[company_domain_col].tolist(),
                                       companies_df[company_country_col].tolist()):
                if is_filled(domain) and is_filled(country):
                    domain_country.setdefault(_key(domain), country)

            # Fill missing countries in contacts
            filled = 0
            countries = contacts_df[contact_country_col].tolist()
            domains = contacts_df[contact_domain_col].tolist()
            for position, (country, domain) in enumerate(zip(countries, domains)):
                if is_filled(country) or not is_filled(domain):
                    continue
                if _key(domain) in domain_country:
                    _set_text(contacts_df, position, contact_country_col, domain_country[_key(domain)])
                    filled += 1

            if filled:
                fixes.append(f"Filled {filled} contact country values from company data")

        # 3. Detect orphaned contacts (company not in companies table)
        orphaned = 0
        if contact_company_col and company_name_col:
            for raw in contacts_df[contact_company_col].tolist():
                if is_filled(raw) and _key(raw) not in canonical_names:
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

        values_a = {_key(v) for v in df_a[col_a].tolist() if is_filled(v)}
        values_b = {_key(v) for v in df_b[col_b].tolist() if is_filled(v)}

        overlap = values_a & values_b

        return {
            "match_field": match_field,
            "dataset_a_records": len(df_a),
            "dataset_b_records": len(df_b),
            "overlapping_records": len(overlap),
            "overlap_rate_a": round(len(overlap) / len(values_a), 3) if values_a else 0,
            "overlap_rate_b": round(len(overlap) / len(values_b), 3) if values_b else 0,
            "sample_overlaps": sorted(overlap)[:10],
        }

    def validate_references(self, df: pd.DataFrame, reference_df: pd.DataFrame,
                           field: str, reference_field: str) -> dict:
        """Validate that field values in df exist in reference_df (referential integrity)."""
        col = self._find_col(df, field)
        ref_col = self._find_col(reference_df, reference_field)

        if not col or not ref_col:
            return {"error": "Column not found"}

        valid_values = {_key(v) for v in reference_df[ref_col].tolist() if is_filled(v)}
        df_values = [_key(v) for v in df[col].tolist() if is_filled(v)]

        invalid = [v for v in df_values if v not in valid_values]
        invalid_count = len(invalid)

        return {
            "field_checked": col,
            "reference_field": ref_col,
            "total_records": len(df),
            "valid_references": len(df) - invalid_count,
            "invalid_references": invalid_count,
            "integrity_rate": round(1 - invalid_count / len(df), 3) if len(df) > 0 else 1,
            "invalid_samples": invalid[:10],
        }

    def get_cleaning_log(self) -> list[dict]:
        return self.cleaning_log

    def _find_col(self, df: pd.DataFrame, keyword: str) -> str | None:
        """The source column for a field. Engine-made columns ("email_category") are never picked."""
        keyword = str(keyword).lower()
        by_name = {str(c).lower(): c for c in df.columns}
        if keyword in by_name:
            return by_name[keyword]

        if keyword == "email":
            found = primary_email_column(df, prefer_normalized=False)
            if found:
                return found
        elif keyword == "company":
            found = company_columns(df)
            if found:
                return found[0]
        elif keyword == "country":
            found = country_columns(df)
            if found:
                return found[0]
        elif keyword == "domain":
            found = website_columns(df)
            if found:
                return found[0]
        elif keyword == "title":
            found = title_column(df)
            if found:
                return found

        for col in df.columns:
            if keyword in str(col).lower() and not is_derived(col):
                return col
        return None
