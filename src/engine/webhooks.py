"""Webhook management — configure outbound webhooks for events and data changes."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime


class WebhookConfig:
    """Configuration for an outbound webhook."""

    def __init__(self, name: str, url: str, events: list[str],
                 secret: str = None, headers: dict = None):
        self.id = hashlib.md5(f"{name}-{datetime.now().isoformat()}".encode()).hexdigest()[:10]
        self.name = name
        self.url = url
        self.events = events  # e.g. ["record.created", "record.enriched", "dedup.completed"]
        self.secret = secret
        self.headers = headers or {}
        self.active = True
        self.created_at = datetime.now().isoformat()
        self.delivery_count = 0
        self.last_delivery: str | None = None
        self.last_status: str | None = None

    def sign_payload(self, payload: str) -> str:
        """Generate HMAC signature for payload verification."""
        if not self.secret:
            return ""
        return hmac.new(
            self.secret.encode(),
            payload.encode(),
            hashlib.sha256
        ).hexdigest()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "events": self.events,
            "active": self.active,
            "headers": {k: "***" for k in self.headers},  # mask header values
            "has_secret": bool(self.secret),
            "created_at": self.created_at,
            "delivery_count": self.delivery_count,
            "last_delivery": self.last_delivery,
            "last_status": self.last_status,
        }


class WebhookManager:
    """Manages webhook configurations and event dispatching."""

    SUPPORTED_EVENTS = [
        "record.created",
        "record.updated",
        "record.enriched",
        "record.deleted",
        "record.suppressed",
        "batch.imported",
        "batch.exported",
        "dedup.completed",
        "validation.completed",
        "pipeline.completed",
        "alert.triggered",
        "contract.violated",
        "retention.enforced",
        "identity.resolved",
    ]

    def __init__(self):
        self.webhooks: dict[str, WebhookConfig] = {}
        self.event_log: list[dict] = []

    def register(self, name: str, url: str, events: list[str],
                 secret: str = None, headers: dict = None) -> WebhookConfig:
        """Register a new webhook."""
        webhook = WebhookConfig(name, url, events, secret, headers)
        self.webhooks[webhook.id] = webhook
        return webhook

    def unregister(self, webhook_id: str) -> bool:
        if webhook_id in self.webhooks:
            del self.webhooks[webhook_id]
            return True
        return False

    def toggle(self, webhook_id: str) -> bool:
        if webhook_id in self.webhooks:
            self.webhooks[webhook_id].active = not self.webhooks[webhook_id].active
            return True
        return False

    def dispatch_event(self, event: str, payload: dict) -> list[dict]:
        """Dispatch an event to all matching webhooks.

        Note: In production this would make HTTP calls. For the portfolio,
        we simulate delivery and log the payloads.
        """
        deliveries = []

        for webhook in self.webhooks.values():
            if not webhook.active:
                continue
            if event not in webhook.events and "*" not in webhook.events:
                continue

            # Build delivery payload
            delivery = {
                "webhook_id": webhook.id,
                "webhook_name": webhook.name,
                "url": webhook.url,
                "event": event,
                "timestamp": datetime.now().isoformat(),
                "payload": payload,
                "status": "delivered",  # simulated
            }

            webhook.delivery_count += 1
            webhook.last_delivery = delivery["timestamp"]
            webhook.last_status = "delivered"

            deliveries.append(delivery)

        # Log event
        self.event_log.append({
            "event": event,
            "timestamp": datetime.now().isoformat(),
            "webhooks_notified": len(deliveries),
            "payload_keys": list(payload.keys()),
        })

        return deliveries

    def get_event_log(self, limit: int = 50) -> list[dict]:
        return self.event_log[-limit:]

    def list_webhooks(self) -> list[dict]:
        return [w.to_dict() for w in self.webhooks.values()]

    def get_stats(self) -> dict:
        return {
            "total_webhooks": len(self.webhooks),
            "active_webhooks": sum(1 for w in self.webhooks.values() if w.active),
            "total_events_dispatched": len(self.event_log),
            "total_deliveries": sum(w.delivery_count for w in self.webhooks.values()),
            "supported_events": self.SUPPORTED_EVENTS,
        }
