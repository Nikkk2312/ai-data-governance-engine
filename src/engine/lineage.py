"""Data lineage log: the origin and transformation history a caller reports for a field.

The tracker stores what it is told through its ``record_*`` methods. It does
not watch the pipeline by itself, so a field has lineage only when the code
that changed it reported the change here.
"""

from __future__ import annotations

from datetime import datetime


class LineageTracker:
    """Keeps the reported lineage of each field: how it got its value.

    Records:
    - Source (which file/API/provider)
    - Transformations applied
    - When each value was set
    - Confidence and provenance
    """

    def __init__(self):
        self.records: dict[str, dict] = {}  # record_id -> field lineage
        self.transformations: list[dict] = []
        self.sources: dict[str, dict] = {}

    def register_source(self, source_id: str, source_type: str, metadata: dict = None):
        """Register a data source."""
        self.sources[source_id] = {
            "id": source_id,
            "type": source_type,  # csv, api, manual, enrichment, derivation
            "registered_at": datetime.now().isoformat(),
            "metadata": metadata or {},
        }

    def record_field_origin(self, record_id: str, field: str, value,
                           source_id: str, confidence: float = 1.0):
        """Record where a field value came from."""
        if record_id not in self.records:
            self.records[record_id] = {}

        if field not in self.records[record_id]:
            self.records[record_id][field] = []

        self.records[record_id][field].append({
            "value": str(value) if value is not None else None,
            "source": source_id,
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "type": "origin",
        })

    def record_transformation(self, record_id: str, field: str,
                             operation: str, old_value, new_value,
                             transform_name: str = None):
        """Record a transformation applied to a field."""
        if record_id not in self.records:
            self.records[record_id] = {}

        if field not in self.records[record_id]:
            self.records[record_id][field] = []

        entry = {
            "operation": operation,
            "transform": transform_name,
            "old_value": str(old_value) if old_value is not None else None,
            "new_value": str(new_value) if new_value is not None else None,
            "timestamp": datetime.now().isoformat(),
            "type": "transformation",
        }
        self.records[record_id][field].append(entry)

        self.transformations.append({
            "record_id": record_id,
            "field": field,
            **entry,
        })

    def record_batch_transform(self, operation: str, fields_affected: list[str],
                              records_affected: int, description: str = None):
        """Record a batch transformation (applied to many records)."""
        self.transformations.append({
            "type": "batch",
            "operation": operation,
            "fields_affected": fields_affected,
            "records_affected": records_affected,
            "description": description,
            "timestamp": datetime.now().isoformat(),
        })

    def get_field_lineage(self, record_id: str, field: str) -> list[dict]:
        """Get the full lineage history for a specific field on a record."""
        return self.records.get(record_id, {}).get(field, [])

    def get_record_lineage(self, record_id: str) -> dict:
        """Get full lineage for all fields on a record."""
        return self.records.get(record_id, {})

    def get_transformation_log(self, limit: int = 100) -> list[dict]:
        """Get recent transformations."""
        return self.transformations[-limit:]

    def get_field_sources(self, field: str) -> dict:
        """Get all sources that contributed to a specific field across records."""
        sources = {}
        for record_id, fields in self.records.items():
            if field in fields:
                for entry in fields[field]:
                    source = entry.get("source", entry.get("operation", "unknown"))
                    if source not in sources:
                        sources[source] = 0
                    sources[source] += 1
        return sources

    def get_summary(self) -> dict:
        """Get lineage tracking summary."""
        total_entries = sum(
            len(entries) for fields in self.records.values() for entries in fields.values()
        )
        return {
            "tracked_records": len(self.records),
            "total_lineage_entries": total_entries,
            "total_transformations": len(self.transformations),
            "registered_sources": len(self.sources),
            "sources": list(self.sources.keys()),
        }

    def export_lineage_graph(self, record_id: str) -> dict:
        """Export lineage as a graph structure for visualization."""
        lineage = self.get_record_lineage(record_id)
        nodes = []
        edges = []

        # Source nodes
        for field, entries in lineage.items():
            field_node = {"id": f"field_{field}", "type": "field", "label": field}
            nodes.append(field_node)

            for i, entry in enumerate(entries):
                entry_node = {
                    "id": f"{field}_{i}",
                    "type": entry.get("type", "unknown"),
                    "label": entry.get("source", entry.get("operation", "?")),
                    "timestamp": entry.get("timestamp"),
                }
                nodes.append(entry_node)
                edges.append({"from": entry_node["id"], "to": field_node["id"]})

        return {"nodes": nodes, "edges": edges}
