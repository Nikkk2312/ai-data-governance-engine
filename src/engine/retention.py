"""Data retention policy engine: set a maximum age per date field and act on older records.

Nothing here runs on a timer. ``evaluate`` reports what the policies would
touch and ``enforce`` applies them (flag, delete or anonymize) when it is called.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from engine.columns import email_columns, parse_dates, person_name_columns, phone_columns, text

REDACTED = "[REDACTED]"

# Engine copies of a personal column ("email_normalized", "phone_e164") hold the same data.
_COPY_SUFFIXES = ("_normalized", "_canonical", "_clean", "_standardized", "_e164", "_national")

_ADDRESS_COLUMNS = {
    "address", "street", "street_address", "address1", "address2", "address_line1", "address_line2",
    "address_line_1", "address_line_2", "zip", "zipcode", "zip_code", "postal_code", "postcode",
}
_OTHER_PERSONAL_COLUMNS = {
    "alt_emails", "date_of_birth", "dob", "birth_date", "ssn", "social_security", "passport",
    "drivers_license", "ip_address", "device_id",
}


def _key(value) -> str:
    """A cell as lower-case text for comparing. 5 and 5.0 give the same key; empty gives ""."""
    key = text(value).lower()
    if key.endswith(".0") and key[:-2].lstrip("-").isdigit():
        key = key[:-2]
    return key


def personal_columns(df: pd.DataFrame) -> list[str]:
    """Columns that identify a person: emails, phones, names, postal address and profile links.

    Company name, job title and engine flags such as ``email_category`` or
    ``phone_valid`` are not in this list: they do not identify a person on
    their own and are left as they are when a record is anonymized.
    """
    base = list(email_columns(df)) + list(phone_columns(df)) + list(person_name_columns(df))
    found = list(base)
    for col in df.columns:
        lower = str(col).lower()
        if col in found:
            continue
        is_copy = any(lower == f"{str(b).lower()}{suffix}" for b in base for suffix in _COPY_SUFFIXES)
        is_address = (
            lower in _ADDRESS_COLUMNS
            or (lower.endswith("_address") and "email" not in lower)
            or lower.startswith("address_")
        )
        is_profile = "linkedin" in lower and "company" not in lower
        if is_copy or is_address or is_profile or lower in _OTHER_PERSONAL_COLUMNS:
            found.append(col)
    return found


class RetentionPolicy:
    """Defines a data retention rule."""

    def __init__(self, name: str, field: str, max_age_days: int,
                 action: str = "flag", condition: dict = None):
        self.name = name
        self.field = field  # date field to check age against
        self.max_age_days = max_age_days
        self.action = action  # flag, delete, anonymize
        self.condition = condition  # optional filter condition
        self.created_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "field": self.field,
            "max_age_days": self.max_age_days,
            "action": self.action,
            "condition": self.condition,
            "created_at": self.created_at,
        }


class RetentionManager:
    """Manages multiple retention policies and enforces them."""

    def __init__(self):
        self.policies: list[RetentionPolicy] = []

    def add_policy(self, name: str, field: str, max_age_days: int,
                   action: str = "flag", condition: dict = None) -> RetentionPolicy:
        policy = RetentionPolicy(name, field, max_age_days, action, condition)
        self.policies.append(policy)
        return policy

    def remove_policy(self, name: str) -> bool:
        before = len(self.policies)
        self.policies = [p for p in self.policies if p.name != name]
        return len(self.policies) < before

    def _expired_mask(self, df: pd.DataFrame, policy: RetentionPolicy, now: datetime):
        """Rows the policy applies to, plus the cutoff and an error text (or None).

        A condition on a column the data does not have matches no row. It is
        never read as "no condition".
        """
        cutoff = now - timedelta(days=policy.max_age_days)
        # parse_dates reads mixed formats and timezone-aware values
        dates = parse_dates(df[policy.field])
        mask = (dates < pd.Timestamp(cutoff)).fillna(False).to_numpy(dtype=bool)

        error = None
        if policy.condition:
            if not isinstance(policy.condition, dict):
                error = "Condition must be a dict of column -> value"
            else:
                missing = [str(col) for col in policy.condition if col not in df.columns]
                if missing:
                    error = f"Condition column(s) not found: {', '.join(missing)}"
            if error:
                mask = mask & False
            else:
                for col, val in policy.condition.items():
                    wanted = [_key(v) for v in val] if isinstance(val, (list, tuple, set)) else [_key(val)]
                    wanted = [w for w in wanted if w]
                    mask = mask & df[col].map(_key).isin(wanted).to_numpy(dtype=bool)
        return mask, cutoff, error

    def evaluate(self, df: pd.DataFrame) -> dict:
        """Evaluate all policies against a DataFrame. Returns report."""
        results = []
        total_affected = 0
        now = datetime.now()

        for policy in self.policies:
            if policy.field not in df.columns:
                results.append({
                    "policy": policy.name,
                    "status": "skipped",
                    "reason": f"Field '{policy.field}' not found",
                })
                continue

            expired_mask, cutoff, error = self._expired_mask(df, policy, now)
            affected = int(expired_mask.sum())
            total_affected += affected

            result = {
                "policy": policy.name,
                "field": policy.field,
                "max_age_days": policy.max_age_days,
                "action": policy.action,
                "records_affected": affected,
                "cutoff_date": cutoff.isoformat(),
                "percentage": round(affected / len(df) * 100, 1) if len(df) > 0 else 0,
            }
            if error:
                result["status"] = "skipped"
                result["reason"] = error
            results.append(result)

        return {
            "policies_evaluated": len(results),
            "total_records_affected": total_affected,
            "results": results,
        }

    def enforce(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Apply the retention policies now: flag, delete or anonymize expired records.

        "anonymize" replaces the values of the personal columns (see
        ``personal_columns``) with "[REDACTED]".
        """
        now = datetime.now()
        actions_taken = []
        skipped = []
        df = df.copy()

        if "retention_status" not in df.columns:
            df["retention_status"] = pd.Series(["active"] * len(df), index=df.index, dtype=object)
        else:
            df["retention_status"] = df["retention_status"].astype(object)

        for policy in self.policies:
            if policy.field not in df.columns:
                continue

            expired_mask, _, error = self._expired_mask(df, policy, now)
            if error:
                skipped.append({"policy": policy.name, "reason": error})
                continue

            affected = int(expired_mask.sum())
            if affected == 0:
                continue

            if policy.action == "flag":
                df.loc[expired_mask, "retention_status"] = "expired"
            elif policy.action == "delete":
                df = df[~expired_mask]
            elif policy.action == "anonymize":
                for field in personal_columns(df):
                    # text cannot be written into a number column as it is
                    if not pd.api.types.is_object_dtype(df[field].dtype):
                        df[field] = df[field].astype(object)
                    df.loc[expired_mask, field] = REDACTED
                df.loc[expired_mask, "retention_status"] = "anonymized"

            actions_taken.append({
                "policy": policy.name,
                "action": policy.action,
                "records_affected": affected,
            })

        summary = {
            "actions_taken": len(actions_taken),
            "details": actions_taken,
            "records_remaining": len(df),
            "policies_skipped": skipped,
        }
        return df, summary

    def list_policies(self) -> list[dict]:
        return [p.to_dict() for p in self.policies]

    def get_default_policies(self) -> list[RetentionPolicy]:
        """Add the default retention policies (once) and return all policies."""
        defaults = [
            ("stale_records_90d", "last_updated", 90, "flag"),
            ("old_records_365d", "created_at", 365, "flag"),
            ("bounced_30d", "bounce_date", 30, "delete"),
        ]
        existing = {p.name for p in self.policies}
        for name, field, days, action in defaults:
            if name not in existing:
                self.add_policy(name, field, days, action)
        return self.policies
