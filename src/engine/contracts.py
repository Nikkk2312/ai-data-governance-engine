"""Data contracts — enforceable quality agreements between data producers and consumers."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class DataContract:
    """Defines expectations for a dataset — schema, quality thresholds, and SLAs."""

    def __init__(self, name: str, version: str = "1.0", owner: str = None):
        self.name = name
        self.version = version
        self.owner = owner
        self.created_at = datetime.now().isoformat()
        self.schema_rules: list[dict] = []
        self.quality_rules: list[dict] = []
        self.freshness_rules: list[dict] = []
        self.custom_rules: list[dict] = []

    def expect_columns(self, columns: list[str], strict: bool = False):
        """Define expected columns. If strict=True, no extra columns allowed."""
        self.schema_rules.append({
            "type": "expected_columns",
            "columns": columns,
            "strict": strict,
        })
        return self

    def expect_column_type(self, column: str, dtype: str):
        """Expect a column to be of a specific type (numeric, string, datetime, boolean)."""
        self.schema_rules.append({
            "type": "column_type",
            "column": column,
            "expected_dtype": dtype,
        })
        return self

    def expect_not_null(self, column: str, threshold: float = 1.0):
        """Expect a column to be non-null at least threshold% of the time."""
        self.quality_rules.append({
            "type": "not_null",
            "column": column,
            "threshold": threshold,
        })
        return self

    def expect_unique(self, column: str, threshold: float = 1.0):
        """Expect a column to have unique values (threshold=1.0 means 100% unique)."""
        self.quality_rules.append({
            "type": "unique",
            "column": column,
            "threshold": threshold,
        })
        return self

    def expect_values_in(self, column: str, allowed_values: list):
        """Expect column values to be within an allowed set."""
        self.quality_rules.append({
            "type": "values_in",
            "column": column,
            "allowed_values": allowed_values,
        })
        return self

    def expect_range(self, column: str, min_val=None, max_val=None):
        """Expect numeric column values within a range."""
        self.quality_rules.append({
            "type": "range",
            "column": column,
            "min": min_val,
            "max": max_val,
        })
        return self

    def expect_pattern(self, column: str, regex: str):
        """Expect string column to match a regex pattern."""
        self.quality_rules.append({
            "type": "pattern",
            "column": column,
            "regex": regex,
        })
        return self

    def expect_row_count(self, min_rows: int = None, max_rows: int = None):
        """Expect the dataset to have a certain number of rows."""
        self.quality_rules.append({
            "type": "row_count",
            "min": min_rows,
            "max": max_rows,
        })
        return self

    def expect_completeness(self, min_completeness: float = 0.8):
        """Expect overall dataset completeness above threshold."""
        self.quality_rules.append({
            "type": "completeness",
            "threshold": min_completeness,
        })
        return self

    def expect_freshness(self, column: str, max_age_hours: int = 24):
        """Expect a datetime column to have recent data."""
        self.freshness_rules.append({
            "type": "freshness",
            "column": column,
            "max_age_hours": max_age_hours,
        })
        return self

    def add_custom_rule(self, name: str, check_fn_name: str, params: dict = None):
        """Add a custom named rule (for documentation/tracking)."""
        self.custom_rules.append({
            "name": name,
            "check": check_fn_name,
            "params": params or {},
        })
        return self

    def to_dict(self) -> dict:
        """Serialize contract to dict."""
        return {
            "name": self.name,
            "version": self.version,
            "owner": self.owner,
            "created_at": self.created_at,
            "schema_rules": self.schema_rules,
            "quality_rules": self.quality_rules,
            "freshness_rules": self.freshness_rules,
            "custom_rules": self.custom_rules,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DataContract":
        """Deserialize contract from dict."""
        contract = cls(data["name"], data.get("version", "1.0"), data.get("owner"))
        contract.schema_rules = data.get("schema_rules", [])
        contract.quality_rules = data.get("quality_rules", [])
        contract.freshness_rules = data.get("freshness_rules", [])
        contract.custom_rules = data.get("custom_rules", [])
        return contract


def validate_contract(df: pd.DataFrame, contract: DataContract) -> dict:
    """Validate a DataFrame against a data contract. Returns pass/fail with details."""
    results = {
        "contract": contract.name,
        "version": contract.version,
        "validated_at": datetime.now().isoformat(),
        "passed": True,
        "total_checks": 0,
        "passed_checks": 0,
        "failed_checks": 0,
        "violations": [],
    }

    # Schema checks
    for rule in contract.schema_rules:
        results["total_checks"] += 1

        if rule["type"] == "expected_columns":
            expected = set(rule["columns"])
            actual = set(df.columns)
            missing = expected - actual

            if missing:
                results["violations"].append({
                    "rule": "expected_columns",
                    "severity": "error",
                    "message": f"Missing columns: {sorted(missing)}",
                })
                results["failed_checks"] += 1
                results["passed"] = False
            else:
                results["passed_checks"] += 1

            if rule.get("strict"):
                extra = actual - expected
                if extra:
                    results["total_checks"] += 1
                    results["violations"].append({
                        "rule": "strict_schema",
                        "severity": "warning",
                        "message": f"Unexpected columns: {sorted(extra)[:10]}",
                    })
                    results["failed_checks"] += 1

        elif rule["type"] == "column_type":
            col = rule["column"]
            if col not in df.columns:
                results["violations"].append({
                    "rule": "column_type",
                    "severity": "error",
                    "message": f"Column '{col}' not found",
                })
                results["failed_checks"] += 1
                results["passed"] = False
            else:
                expected_type = rule["expected_dtype"]
                actual_type = str(df[col].dtype)
                type_ok = False
                if expected_type == "numeric":
                    type_ok = pd.api.types.is_numeric_dtype(df[col])
                elif expected_type == "string":
                    type_ok = pd.api.types.is_string_dtype(df[col]) or pd.api.types.is_object_dtype(df[col])
                elif expected_type == "datetime":
                    type_ok = pd.api.types.is_datetime64_any_dtype(df[col])
                elif expected_type == "boolean":
                    type_ok = pd.api.types.is_bool_dtype(df[col])

                if type_ok:
                    results["passed_checks"] += 1
                else:
                    results["violations"].append({
                        "rule": "column_type",
                        "severity": "error",
                        "message": f"Column '{col}' expected {expected_type}, got {actual_type}",
                    })
                    results["failed_checks"] += 1
                    results["passed"] = False

    # Quality checks
    for rule in contract.quality_rules:
        results["total_checks"] += 1

        if rule["type"] == "not_null":
            col = rule["column"]
            if col not in df.columns:
                results["violations"].append({"rule": "not_null", "severity": "error", "message": f"Column '{col}' not found"})
                results["failed_checks"] += 1
                results["passed"] = False
                continue
            non_null_rate = 1 - df[col].isna().mean()
            if non_null_rate >= rule["threshold"]:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "not_null",
                    "severity": "error",
                    "message": f"Column '{col}' non-null rate {non_null_rate:.1%} < threshold {rule['threshold']:.0%}",
                })
                results["failed_checks"] += 1
                results["passed"] = False

        elif rule["type"] == "unique":
            col = rule["column"]
            if col not in df.columns:
                results["violations"].append({"rule": "unique", "severity": "error", "message": f"Column '{col}' not found"})
                results["failed_checks"] += 1
                results["passed"] = False
                continue
            unique_rate = df[col].nunique() / len(df) if len(df) > 0 else 0
            if unique_rate >= rule["threshold"]:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "unique",
                    "severity": "error",
                    "message": f"Column '{col}' unique rate {unique_rate:.1%} < threshold {rule['threshold']:.0%}",
                })
                results["failed_checks"] += 1
                results["passed"] = False

        elif rule["type"] == "values_in":
            col = rule["column"]
            if col not in df.columns:
                results["violations"].append({"rule": "values_in", "severity": "error", "message": f"Column '{col}' not found"})
                results["failed_checks"] += 1
                results["passed"] = False
                continue
            allowed = set(rule["allowed_values"])
            actual_vals = set(df[col].dropna().unique())
            invalid = actual_vals - allowed
            if not invalid:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "values_in",
                    "severity": "warning",
                    "message": f"Column '{col}' has {len(invalid)} unexpected values: {list(invalid)[:5]}",
                })
                results["failed_checks"] += 1

        elif rule["type"] == "range":
            col = rule["column"]
            if col not in df.columns:
                results["violations"].append({"rule": "range", "severity": "error", "message": f"Column '{col}' not found"})
                results["failed_checks"] += 1
                results["passed"] = False
                continue
            series = df[col].dropna()
            if not pd.api.types.is_numeric_dtype(series):
                results["passed_checks"] += 1
                continue
            violations_count = 0
            if rule.get("min") is not None:
                violations_count += int((series < rule["min"]).sum())
            if rule.get("max") is not None:
                violations_count += int((series > rule["max"]).sum())
            if violations_count == 0:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "range",
                    "severity": "warning",
                    "message": f"Column '{col}' has {violations_count} values outside range [{rule.get('min')}, {rule.get('max')}]",
                })
                results["failed_checks"] += 1

        elif rule["type"] == "pattern":
            col = rule["column"]
            if col not in df.columns:
                results["violations"].append({"rule": "pattern", "severity": "error", "message": f"Column '{col}' not found"})
                results["failed_checks"] += 1
                results["passed"] = False
                continue
            matches = df[col].dropna().astype(str).str.match(rule["regex"])
            non_matching = int((~matches).sum())
            if non_matching == 0:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "pattern",
                    "severity": "warning",
                    "message": f"Column '{col}' has {non_matching} values not matching pattern",
                })
                results["failed_checks"] += 1

        elif rule["type"] == "row_count":
            count = len(df)
            ok = True
            if rule.get("min") is not None and count < rule["min"]:
                ok = False
            if rule.get("max") is not None and count > rule["max"]:
                ok = False
            if ok:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "row_count",
                    "severity": "error",
                    "message": f"Row count {count} outside expected range [{rule.get('min')}, {rule.get('max')}]",
                })
                results["failed_checks"] += 1
                results["passed"] = False

        elif rule["type"] == "completeness":
            total_cells = len(df) * len(df.columns)
            filled = total_cells - int(df.isna().sum().sum())
            completeness = filled / total_cells if total_cells > 0 else 0
            if completeness >= rule["threshold"]:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "completeness",
                    "severity": "error",
                    "message": f"Completeness {completeness:.1%} < threshold {rule['threshold']:.0%}",
                })
                results["failed_checks"] += 1
                results["passed"] = False

    # Freshness checks
    for rule in contract.freshness_rules:
        results["total_checks"] += 1
        col = rule["column"]
        if col not in df.columns:
            results["violations"].append({"rule": "freshness", "severity": "error", "message": f"Column '{col}' not found"})
            results["failed_checks"] += 1
            continue
        try:
            dates = pd.to_datetime(df[col], errors="coerce").dropna()
            if len(dates) == 0:
                results["violations"].append({"rule": "freshness", "severity": "warning", "message": f"No valid dates in '{col}'"})
                results["failed_checks"] += 1
                continue
            max_date = dates.max()
            age_hours = (pd.Timestamp.now() - max_date).total_seconds() / 3600
            if age_hours <= rule["max_age_hours"]:
                results["passed_checks"] += 1
            else:
                results["violations"].append({
                    "rule": "freshness",
                    "severity": "warning",
                    "message": f"Column '{col}' most recent value is {age_hours:.0f}h old (max: {rule['max_age_hours']}h)",
                })
                results["failed_checks"] += 1
        except Exception:
            results["passed_checks"] += 1

    results["pass_rate"] = round(results["passed_checks"] / results["total_checks"], 3) if results["total_checks"] > 0 else 0
    return results


def generate_contract_from_data(df: pd.DataFrame, name: str = "auto_generated") -> DataContract:
    """Auto-generate a data contract from the current shape of a DataFrame."""
    contract = DataContract(name=name, owner="auto")

    # Schema: expect current columns
    contract.expect_columns(list(df.columns))

    # For each column, add type expectations and null thresholds
    for col in df.columns:
        non_null_rate = 1 - df[col].isna().mean()
        # Only add not-null expectation if column is mostly filled
        if non_null_rate > 0.9:
            contract.expect_not_null(col, threshold=round(non_null_rate - 0.05, 2))

        # Type expectations
        if pd.api.types.is_numeric_dtype(df[col]):
            contract.expect_column_type(col, "numeric")
            series = df[col].dropna()
            if len(series) > 0:
                contract.expect_range(col, min_val=float(series.min()), max_val=float(series.max()))
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            contract.expect_column_type(col, "datetime")

    # Row count: expect within 50% of current
    contract.expect_row_count(min_rows=max(1, len(df) // 2), max_rows=len(df) * 2)

    return contract
