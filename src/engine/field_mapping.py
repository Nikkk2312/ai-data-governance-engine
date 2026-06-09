"""Field mapping — configurable source-to-destination field mapping."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class FieldMapper:
    """Manages field mapping configurations for data sync/import."""

    def __init__(self):
        self.mappings: dict[str, dict] = {}  # mapping_id -> config
        self.presets: dict[str, dict] = {
            "hubspot_contacts": {
                "name": "HubSpot Contacts",
                "fields": {
                    "email": "email",
                    "first_name": "firstname",
                    "last_name": "lastname",
                    "company": "company",
                    "phone": "phone",
                    "job_title": "jobtitle",
                    "city": "city",
                    "state": "state",
                    "country": "country",
                    "website": "website",
                    "industry": "industry",
                    "annual_revenue": "annualrevenue",
                    "number_of_employees": "numberofemployees",
                    "lifecycle_stage": "lifecyclestage",
                    "lead_status": "hs_lead_status",
                },
            },
            "salesforce_leads": {
                "name": "Salesforce Leads",
                "fields": {
                    "email": "Email",
                    "first_name": "FirstName",
                    "last_name": "LastName",
                    "company": "Company",
                    "phone": "Phone",
                    "job_title": "Title",
                    "city": "City",
                    "state": "State",
                    "country": "Country",
                    "website": "Website",
                    "industry": "Industry",
                    "annual_revenue": "AnnualRevenue",
                    "number_of_employees": "NumberOfEmployees",
                    "lead_source": "LeadSource",
                    "status": "Status",
                },
            },
            "salesforce_contacts": {
                "name": "Salesforce Contacts",
                "fields": {
                    "email": "Email",
                    "first_name": "FirstName",
                    "last_name": "LastName",
                    "phone": "Phone",
                    "job_title": "Title",
                    "mailing_city": "MailingCity",
                    "mailing_state": "MailingState",
                    "mailing_country": "MailingCountry",
                    "department": "Department",
                },
            },
            "pipedrive_persons": {
                "name": "Pipedrive Persons",
                "fields": {
                    "email": "email",
                    "name": "name",
                    "phone": "phone",
                    "organization": "org_id",
                    "label": "label",
                },
            },
        }

    def create_mapping(self, mapping_id: str, name: str, source_type: str,
                       dest_type: str, field_map: dict,
                       transforms: dict = None) -> dict:
        """Create a new field mapping configuration."""
        self.mappings[mapping_id] = {
            "id": mapping_id,
            "name": name,
            "source_type": source_type,
            "dest_type": dest_type,
            "field_map": field_map,  # {source_field: dest_field}
            "transforms": transforms or {},  # {field: transform_type}
            "created_at": datetime.now().isoformat(),
            "updated_at": datetime.now().isoformat(),
        }
        return self.mappings[mapping_id]

    def get_mapping(self, mapping_id: str) -> dict | None:
        return self.mappings.get(mapping_id)

    def list_mappings(self) -> list[dict]:
        return list(self.mappings.values())

    def get_presets(self) -> dict:
        return self.presets

    def apply_mapping(self, df: pd.DataFrame, mapping_id: str = None,
                      field_map: dict = None) -> tuple[pd.DataFrame, dict]:
        """Apply field mapping to transform column names."""
        if mapping_id and mapping_id in self.mappings:
            config = self.mappings[mapping_id]
            fmap = config["field_map"]
            transforms = config.get("transforms", {})
        elif mapping_id and mapping_id in self.presets:
            fmap = self.presets[mapping_id]["fields"]
            transforms = {}
        elif field_map:
            fmap = field_map
            transforms = {}
        else:
            return df, {"error": "No mapping specified"}

        df = df.copy()
        mapped_count = 0
        unmapped = []

        # Apply column renames
        rename_map = {}
        for source_col, dest_col in fmap.items():
            if source_col in df.columns:
                rename_map[source_col] = dest_col
                mapped_count += 1
            else:
                unmapped.append(source_col)

        df = df.rename(columns=rename_map)

        # Apply transforms
        for field, transform in transforms.items():
            target_col = fmap.get(field, field)
            if target_col in df.columns:
                df[target_col] = _apply_transform(df[target_col], transform)

        report = {
            "fields_mapped": mapped_count,
            "fields_unmapped": len(unmapped),
            "unmapped_fields": unmapped,
            "output_columns": list(df.columns),
        }

        return df, report

    def reverse_mapping(self, mapping_id: str) -> dict:
        """Get the reverse mapping (dest -> source)."""
        if mapping_id in self.mappings:
            fmap = self.mappings[mapping_id]["field_map"]
        elif mapping_id in self.presets:
            fmap = self.presets[mapping_id]["fields"]
        else:
            return {"error": "Mapping not found"}

        return {v: k for k, v in fmap.items()}

    def delete_mapping(self, mapping_id: str) -> dict:
        if mapping_id in self.mappings:
            del self.mappings[mapping_id]
            return {"deleted": True}
        return {"error": "Not found"}

    def update_mapping(self, mapping_id: str, field_map: dict = None,
                       name: str = None) -> dict:
        if mapping_id not in self.mappings:
            return {"error": "Not found"}

        if field_map:
            self.mappings[mapping_id]["field_map"] = field_map
        if name:
            self.mappings[mapping_id]["name"] = name
        self.mappings[mapping_id]["updated_at"] = datetime.now().isoformat()
        return self.mappings[mapping_id]


def _apply_transform(series: pd.Series, transform: str) -> pd.Series:
    """Apply a transform to a column."""
    if transform == "lowercase":
        return series.astype(str).str.lower()
    elif transform == "uppercase":
        return series.astype(str).str.upper()
    elif transform == "titlecase":
        return series.astype(str).str.title()
    elif transform == "strip":
        return series.astype(str).str.strip()
    elif transform == "to_int":
        return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)
    elif transform == "to_float":
        return pd.to_numeric(series, errors="coerce")
    elif transform == "to_date":
        return pd.to_datetime(series, errors="coerce")
    elif transform == "boolean":
        return series.apply(lambda x: str(x).lower() in ["true", "1", "yes", "y"])
    return series
