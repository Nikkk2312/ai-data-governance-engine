"""Workflow automation — trigger actions based on signals, scores, and data changes."""

from __future__ import annotations

from datetime import datetime

import pandas as pd


class WorkflowTrigger:
    """A trigger condition for a workflow."""

    def __init__(self, trigger_type: str, field: str = None, operator: str = None,
                 value=None, threshold: float = None):
        self.trigger_type = trigger_type  # field_change, score_threshold, signal_detected, stage_change
        self.field = field
        self.operator = operator  # >=, <=, ==, !=, contains, in
        self.value = value
        self.threshold = threshold

    def evaluate(self, record: dict, context: dict = None) -> bool:
        """Evaluate if this trigger fires for a given record."""
        if self.trigger_type == "score_threshold":
            score = self._get_numeric(record, self.field)
            if score is None:
                return False
            if self.operator == ">=":
                return score >= self.threshold
            elif self.operator == "<=":
                return score <= self.threshold
            elif self.operator == ">":
                return score > self.threshold

        elif self.trigger_type == "field_value":
            val = str(record.get(self.field, "")).lower().strip()
            if self.operator == "==":
                return val == str(self.value).lower()
            elif self.operator == "!=":
                return val != str(self.value).lower()
            elif self.operator == "contains":
                return str(self.value).lower() in val
            elif self.operator == "in":
                return val in [str(v).lower() for v in self.value]

        elif self.trigger_type == "field_not_empty":
            val = record.get(self.field)
            return val is not None and str(val).strip() != "" and str(val) != "nan"

        elif self.trigger_type == "field_empty":
            val = record.get(self.field)
            return val is None or str(val).strip() == "" or str(val) == "nan"

        return False

    def _get_numeric(self, record: dict, field: str) -> float | None:
        val = record.get(field)
        if val is None:
            # Try partial match
            for k, v in record.items():
                if field in k.lower():
                    val = v
                    break
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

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
        """Execute the action on a record, returns modified record."""
        if self.action_type == "set_field":
            record[self.params["field"]] = self.params["value"]
        elif self.action_type == "tag":
            tags = record.get("_tags", [])
            if isinstance(tags, str):
                tags = [tags]
            tags.append(self.params.get("tag", "automated"))
            record["_tags"] = tags
        elif self.action_type == "assign_owner":
            record["assigned_owner"] = self.params.get("owner", "")
        elif self.action_type == "move_stage":
            record["lifecycle_stage"] = self.params.get("stage", "")
        elif self.action_type == "score_boost":
            boost = self.params.get("boost", 10)
            for key in record:
                if "score" in key.lower():
                    try:
                        record[key] = min(float(record[key]) + boost, 100)
                    except (ValueError, TypeError):
                        pass
                    break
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
        if triggers:
            for t in triggers:
                w.add_trigger(t.get("type", "field_value"), **{k: v for k, v in t.items() if k != "type"})
        if actions:
            for a in actions:
                w.add_action(a.get("type", "set_field"), a.get("params", {}))
        self.workflows.append(w)
        return w

    def run_workflows(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        """Run all enabled workflows against the DataFrame."""
        df = df.copy()
        total_executions = 0
        workflow_results = {}

        for workflow in self.workflows:
            if not workflow.enabled:
                continue

            fired_count = 0
            for idx, row in df.iterrows():
                record = row.to_dict()
                if workflow.evaluate(record):
                    record = workflow.execute(record)
                    for key, val in record.items():
                        if key in df.columns:
                            df.at[idx, key] = val
                        elif key.startswith("_"):
                            pass
                        else:
                            df.at[idx, key] = val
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
