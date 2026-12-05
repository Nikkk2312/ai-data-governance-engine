"""Workflow automation: run fixed actions when a record meets trigger conditions."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from engine.columns import as_percent, is_filled, text

# Scores this engine stores as a fraction (0 to 1). Thresholds are usually
# written as 0 to 100, so both sides are read as a percentage before comparing.
FRACTION_SCORE_FIELDS = {"icp_score"}

# Funnel order used by "move_stage". Long and short labels name the same stage.
_STAGE_RANK = {
    "subscriber": 0, "lead": 1,
    "marketing_qualified": 2, "mql": 2, "marketing_qualified_lead": 2,
    "sales_qualified": 3, "sql": 3, "sales_qualified_lead": 3,
    "opportunity": 4, "customer": 5, "evangelist": 6, "churned": 7,
}

# Record keys that are written to the DataFrame under a plain column name.
_RECORD_KEY_TO_COLUMN = {"_tags": "workflow_tags", "_alert": "workflow_alert"}


def _stage_rank(stage) -> int | None:
    key = text(stage).lower().replace("-", "_").replace(" ", "_")
    return _STAGE_RANK.get(key)


def _set_cell(df: pd.DataFrame, position: int, column: str, value) -> None:
    """Write one cell by row position. The column is widened when the value would not fit it."""
    dtype = df[column].dtype
    types = pd.api.types
    if not types.is_object_dtype(dtype) and is_filled(value):
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        fits = (
            (isinstance(value, str) and types.is_string_dtype(dtype))
            or (isinstance(value, bool) and types.is_bool_dtype(dtype))
            or (is_number and types.is_float_dtype(dtype))
            or (isinstance(value, int) and not isinstance(value, bool) and types.is_integer_dtype(dtype))
        )
        if not fits:
            # pandas refuses text in a number column (and the reverse)
            df[column] = df[column].astype(object)
    elif not is_filled(value) and (types.is_integer_dtype(dtype) or types.is_bool_dtype(dtype)):
        df[column] = df[column].astype(object)  # these dtypes cannot hold "missing"
    df.iat[position, df.columns.get_loc(column)] = value


def _same_value(a, b) -> bool:
    """True when two cell values are equal. Two missing values count as equal here."""
    if not is_filled(a) and not is_filled(b):
        return True
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


class WorkflowTrigger:
    """A trigger condition for a workflow."""

    def __init__(self, trigger_type: str, field: str = None, operator: str = None,
                 value=None, threshold: float = None):
        self.trigger_type = trigger_type  # score_threshold, field_value, field_not_empty, field_empty
        self.field = field
        self.operator = operator  # >=, <=, >, <, ==, !=, contains, in
        self.value = value
        self.threshold = threshold

    def evaluate(self, record: dict, context: dict = None) -> bool:
        """Evaluate if this trigger fires for a given record.

        A missing value never passes a comparison, and an unknown trigger type
        or operator never fires.
        """
        if self.trigger_type == "score_threshold":
            score = self._get_numeric(record, self.field)
            threshold = self.threshold if self.threshold is not None else self.value
            try:
                threshold = float(threshold)
            except (TypeError, ValueError):
                return False
            if score is None or threshold != threshold:
                return False
            if str(self.field).lower() in FRACTION_SCORE_FIELDS:
                score, threshold = as_percent(score), as_percent(threshold)
            if self.operator == ">=":
                return score >= threshold
            elif self.operator == "<=":
                return score <= threshold
            elif self.operator == ">":
                return score > threshold
            elif self.operator == "<":
                return score < threshold
            elif self.operator in ("==", "="):
                return score == threshold
            elif self.operator == "!=":
                return score != threshold

        elif self.trigger_type == "field_value":
            raw = record.get(self.field)
            if not is_filled(raw):
                return False  # nothing to compare: a missing value passes no test
            val = text(raw).lower()
            if self.operator in ("==", "="):
                return val == str(self.value).lower()
            elif self.operator == "!=":
                return val != str(self.value).lower()
            elif self.operator == "contains":
                return is_filled(self.value) and str(self.value).lower() in val
            elif self.operator == "in":
                options = self.value if isinstance(self.value, (list, tuple, set)) else [self.value]
                return val in [str(v).lower() for v in options if is_filled(v)]

        elif self.trigger_type == "field_not_empty":
            return is_filled(record.get(self.field))

        elif self.trigger_type == "field_empty":
            return not is_filled(record.get(self.field))

        return False

    def _get_numeric(self, record: dict, field: str) -> float | None:
        if field is None:
            return None
        val = record.get(field)
        if val is None:
            # Same name in another case ("ICP_Score")
            for k, v in record.items():
                if str(k).lower() == str(field).lower():
                    val = v
                    break
        if not is_filled(val) or isinstance(val, bool):
            return None
        try:
            number = float(val)
        except (TypeError, ValueError):
            return None
        return None if number != number else number

    def to_dict(self) -> dict:
        return {
            "trigger_type": self.trigger_type,
            "field": self.field,
            "operator": self.operator,
            "value": self.value,
            "threshold": self.threshold,
        }


class WorkflowAction:
    """An action to execute when a workflow triggers."""

    def __init__(self, action_type: str, params: dict = None):
        self.action_type = action_type  # set_field, tag, assign_owner, move_stage, alert, score_boost
        self.params = params or {}

    def execute(self, record: dict) -> dict:
        """Execute the action on a record, returns modified record.

        - move_stage only moves a record forward in the funnel. A record that is
          already at a later stage, or holds a stage label this engine does not
          know, is left alone unless the params say ``"force": True``.
        - score_boost changes one named score: ``params["field"]``, or the first
          of lead_score, score, icp_score that the record has. It never touches
          other columns that happen to have "score" in the name.
        """
        if self.action_type == "set_field":
            if "field" in self.params:
                record[self.params["field"]] = self.params.get("value")
        elif self.action_type == "tag":
            tags = record.get("_tags")
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            elif isinstance(tags, (list, tuple, set)):
                tags = list(tags)
            else:
                tags = []
            tag = self.params.get("tag", "automated")
            if tag not in tags:
                tags.append(tag)
            record["_tags"] = tags
        elif self.action_type == "assign_owner":
            record["assigned_owner"] = self.params.get("owner", "")
        elif self.action_type == "move_stage":
            target = self.params.get("stage", "")
            current = record.get("lifecycle_stage")
            if self.params.get("force") or not is_filled(current):
                record["lifecycle_stage"] = target
            else:
                current_rank, target_rank = _stage_rank(current), _stage_rank(target)
                if current_rank is not None and target_rank is not None and target_rank > current_rank:
                    record["lifecycle_stage"] = target
        elif self.action_type == "score_boost":
            boost = self.params.get("boost", 10)
            field = self.params.get("field")
            if field is None:
                field = next((k for k in ("lead_score", "score", "icp_score") if k in record), None)
            if field is not None and field in record and is_filled(record[field]):
                try:
                    current = float(record[field])
                    if str(field).lower() in FRACTION_SCORE_FIELDS:
                        record[field] = min(current + float(boost) / 100, 1.0)
                    else:
                        record[field] = min(current + float(boost), 100)
                except (ValueError, TypeError):
                    pass
        elif self.action_type == "alert":
            record["_alert"] = self.params.get("message", "Workflow triggered")

        return record

    def to_dict(self) -> dict:
        return {"action_type": self.action_type, "params": self.params}


class Workflow:
    """A complete workflow with triggers and actions."""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.triggers: list[WorkflowTrigger] = []
        self.actions: list[WorkflowAction] = []
        self.enabled = True
        self.trigger_mode = "all"  # all = AND, any = OR
        self.created_at = datetime.now().isoformat()
        self.execution_count = 0
        self.last_executed: str | None = None

    def add_trigger(self, trigger_type: str, **kwargs) -> WorkflowTrigger:
        t = WorkflowTrigger(trigger_type, **kwargs)
        self.triggers.append(t)
        return t

    def add_action(self, action_type: str, params: dict = None) -> WorkflowAction:
        a = WorkflowAction(action_type, params)
        self.actions.append(a)
        return a

    def evaluate(self, record: dict) -> bool:
        """Check if workflow should fire for this record."""
        if not self.enabled or not self.triggers:
            return False

        if self.trigger_mode == "all":
            return all(t.evaluate(record) for t in self.triggers)
        else:
            return any(t.evaluate(record) for t in self.triggers)

    def execute(self, record: dict) -> dict:
        """Execute all actions on the record."""
        for action in self.actions:
            record = action.execute(record)
        self.execution_count += 1
        self.last_executed = datetime.now().isoformat()
        return record

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "enabled": self.enabled,
            "trigger_mode": self.trigger_mode,
            "triggers": [t.to_dict() for t in self.triggers],
            "actions": [a.to_dict() for a in self.actions],
            "execution_count": self.execution_count,
            "last_executed": self.last_executed,
            "created_at": self.created_at,
        }


class WorkflowEngine:
    """Manages and executes workflows."""

    def __init__(self):
        self.workflows: list[Workflow] = []
        self._load_defaults()

    def _load_defaults(self):
        """Load default GTM workflows."""
        # High-score alert
        w = Workflow("high_score_alert", "Alert when lead score exceeds 80")
        w.add_trigger("score_threshold", field="icp_score", operator=">=", threshold=80)
        w.add_action("tag", {"tag": "high_priority"})
        w.add_action("set_field", {"field": "priority", "value": "high"})
        self.workflows.append(w)

        # Auto-qualify leads with email + company + title
        w = Workflow("auto_qualify", "Auto-qualify leads with complete data")
        w.add_trigger("field_not_empty", field="email")
        w.add_trigger("field_not_empty", field="company")
        w.add_trigger("field_not_empty", field="title")
        w.add_action("move_stage", {"stage": "marketing_qualified"})
        self.workflows.append(w)

    def create_workflow(self, name: str, description: str = "",
                       triggers: list[dict] = None, actions: list[dict] = None) -> Workflow:
        """Create a new workflow."""
        w = Workflow(name, description)
        # Accepts both the short keys ("type") and the keys to_dict() writes
        # ("trigger_type", "action_type"), so a saved workflow can be loaded back.
        trigger_args = ("field", "operator", "value", "threshold")
        for t in triggers or []:
            if not isinstance(t, dict):
                continue
            trigger_type = t.get("type") or t.get("trigger_type") or "field_value"
            w.add_trigger(trigger_type, **{k: t[k] for k in trigger_args if k in t})
        for a in actions or []:
            if not isinstance(a, dict):
                continue
            w.add_action(a.get("type") or a.get("action_type") or "set_field", a.get("params") or {})
        self.workflows.append(w)
        return w

    def run_workflows(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Run all enabled workflows against the DataFrame.

        Tags are written to a ``workflow_tags`` column (comma separated) and
        alert messages to ``workflow_alert``. Rows are addressed by position, so
        any index works and the index is returned unchanged.
        """
        df = df.copy()
        total_executions = 0
        workflow_results = {}

        def write(position: int, column: str, value) -> None:
            if isinstance(value, (list, tuple, set)):
                value = ", ".join(str(v) for v in value)
            if column not in df.columns:
                df[column] = pd.Series([None] * len(df), index=df.index, dtype=object)
            _set_cell(df, position, column, value)

        for workflow in self.workflows:
            if not workflow.enabled:
                continue

            fired_count = 0
            for position in range(len(df)):
                original = df.iloc[position].to_dict()
                record = dict(original)
                # Earlier workflows in this run may have tagged the row already
                if is_filled(original.get("workflow_tags")):
                    record["_tags"] = original["workflow_tags"]
                if workflow.evaluate(record):
                    record = workflow.execute(record)
                    for key, val in record.items():
                        column = _RECORD_KEY_TO_COLUMN.get(key, key)
                        if key in original and _same_value(original[key], val):
                            continue
                        if key == "_tags" and not val:
                            continue
                        write(position, column, val)
                    fired_count += 1

            if fired_count > 0:
                workflow_results[workflow.name] = fired_count
                total_executions += fired_count

        report = {
            "workflows_run": len([w for w in self.workflows if w.enabled]),
            "total_executions": total_executions,
            "by_workflow": workflow_results,
        }

        return df, report

    def list_workflows(self) -> list[dict]:
        return [w.to_dict() for w in self.workflows]

    def get_stats(self) -> dict:
        return {
            "total_workflows": len(self.workflows),
            "enabled": sum(1 for w in self.workflows if w.enabled),
            "total_executions": sum(w.execution_count for w in self.workflows),
        }
