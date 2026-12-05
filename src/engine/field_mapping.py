"""Field mapping: rename columns from a source layout to a destination layout.

A rename that would land on a column that already exists is not done: it is
listed under "conflicts" in the report, so two columns never end up with the
same name. Transforms leave blank cells blank.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from engine.columns import is_filled, parse_dates

TRANSFORMS = ("lowercase", "uppercase", "titlecase", "strip", "to_int", "to_float", "to_date", "boolean")

_TRUE_WORDS = {"true", "1", "yes", "y"}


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
        """Apply field mapping to transform column names.

        A source column that is not in the data is listed under
        "unmapped_fields". A rename whose target name is already taken is
        skipped and listed under "conflicts".
        """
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
        elif mapping_id:
            return df, {"error": f"Unknown mapping: {mapping_id}"}
        else:
            return df, {"error": "No mapping specified"}

        df = df.copy()
        conflicts = []

        # Work out the renames
        present = {src: dest for src, dest in fmap.items() if src in df.columns}
        unmapped = [src for src in fmap if src not in df.columns]

        rename_map = {}
        taken = {}
        for source_col, dest_col in present.items():
            if dest_col == source_col:
                rename_map[source_col] = dest_col
                continue
            # The target is free when no column has that name, or the column that has it is itself moving away.
            exists_and_stays = dest_col in df.columns and present.get(dest_col, dest_col) == dest_col
            if exists_and_stays:
                conflicts.append({"source": source_col, "target": dest_col,
                                  "reason": f"Column '{dest_col}' already exists"})
            elif dest_col in taken:
                conflicts.append({"source": source_col, "target": dest_col,
                                  "reason": f"Column '{taken[dest_col]}' is already mapped to '{dest_col}'"})
            else:
                rename_map[source_col] = dest_col
                taken[dest_col] = source_col

        df = df.rename(columns=rename_map)

        # Apply transforms
        transform_errors = []
        for field, transform in (transforms or {}).items():
            target_col = rename_map.get(field, field)
            if target_col not in df.columns:
                transform_errors.append(f"Column '{field}' not found for transform {transform!r}")
            elif transform not in TRANSFORMS:
                transform_errors.append(f"Unknown transform {transform!r} for '{field}'")
            else:
                df[target_col] = _apply_transform(df[target_col], transform)

        report = {
            "fields_mapped": len(rename_map),
            "fields_unmapped": len(unmapped),
            "unmapped_fields": unmapped,
            "conflicts": conflicts,
            "output_columns": list(df.columns),
        }
        if transform_errors:
            report["transform_errors"] = transform_errors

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


def _text_transform(series: pd.Series, change) -> pd.Series:
    """Apply a text change to the filled cells only. Blank cells stay blank."""
    values = [change(str(v)) if is_filled(v) else v for v in series]
    return pd.Series(values, index=series.index, dtype=object).infer_objects()


def _to_bool(value):
    """True or False for a filled cell, None for a blank one."""
    if not is_filled(value):
        return None
    if isinstance(value, bool):
        return value
    try:
        return float(value) == 1.0
    except (TypeError, ValueError):
        return str(value).strip().lower() in _TRUE_WORDS


def _apply_transform(series: pd.Series, transform: str) -> pd.Series:
    """Apply a transform to a column.

    Blank cells stay blank: they do not become the text "nan", the number 0
    or False. With "to_int" a column that has blanks is kept as whole
    numbers stored as floats, because an integer column cannot hold a blank.
    """
    if transform == "lowercase":
        return _text_transform(series, str.lower)
    elif transform == "uppercase":
        return _text_transform(series, str.upper)
    elif transform == "titlecase":
        return _text_transform(series, str.title)
    elif transform == "strip":
        return _text_transform(series, str.strip)
    elif transform == "to_int":
        numbers = pd.to_numeric(series, errors="coerce").astype(float)
        numbers = numbers.where(~numbers.isin([float("inf"), float("-inf")]))
        whole = np.trunc(numbers)  # 5.7 gives 5, -5.7 gives -5, a blank stays blank
        return whole.astype(int) if not whole.isna().any() else whole
    elif transform == "to_float":
        return pd.to_numeric(series, errors="coerce")
    elif transform == "to_date":
        return parse_dates(series)
    elif transform == "boolean":
        flags = [_to_bool(v) for v in series]
        if any(flag is None for flag in flags):
            return pd.Series(flags, index=series.index, dtype=object)
        return pd.Series(flags, index=series.index, dtype=bool)
    return series
