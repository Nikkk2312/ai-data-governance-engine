"""Webhook management: configure outbound webhooks and log the events they would receive.

No HTTP request is ever sent from here. This code runs as a public demo, and a
server that calls addresses typed in by visitors is not wanted. For every
matching webhook, dispatch builds the exact JSON body, signs it with
HMAC-SHA256 when the webhook has a secret, and logs the result with the status
"simulated_not_sent".
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from datetime import datetime

SIMULATED_STATUS = "simulated_not_sent"
SIMULATED_NOTE = (
    "Simulated: no HTTP request was sent. The body and signature are what a real delivery would carry."
)
SIGNATURE_HEADER = "X-Webhook-Signature"
TEST_EVENT = "test.ping"


class WebhookConfig:
    """Configuration for an outbound webhook."""

    def __init__(self, name: str, url: str, events: list[str],
                 secret: str = None, headers: dict = None):
        self.id = uuid.uuid4().hex[:12]
        self.name = name
        self.url = url
        if isinstance(events, str):
            events = [events]
        self.events = list(events or [])  # e.g. ["record.created", "record.enriched", "dedup.completed"]
        self.secret = secret
        self.headers = headers if isinstance(headers, dict) else {}
        self.active = True
        self.created_at = datetime.now().isoformat()
        self.delivery_count = 0  # simulated deliveries logged, none of them sent
        self.last_delivery: str | None = None
        self.last_status: str | None = None

    def sign_payload(self, payload: str) -> str:
        """Generate the HMAC-SHA256 signature a receiver would use to verify the body."""
        if not self.secret:
            return ""
        return hmac.new(
            str(self.secret).encode(),
            payload.encode(),
            hashlib.sha256
        ).hexdigest()

    def unknown_events(self) -> list[str]:
        """Subscribed event names that no part of the engine emits (a typo, most often)."""
        known = set(WebhookManager.SUPPORTED_EVENTS) | {"*", TEST_EVENT}
        return [e for e in self.events if e not in known]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "events": self.events,
            "unknown_events": self.unknown_events(),
            "active": self.active,
            "headers": {k: "***" for k in self.headers},  # mask header values
            "has_secret": bool(self.secret),
            "created_at": self.created_at,
            "delivery_count": self.delivery_count,
            "last_delivery": self.last_delivery,
            "last_status": self.last_status,
            "simulated": True,
        }


class WebhookManager:
    """Manages webhook configurations and logs the deliveries an event would cause."""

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
        """Log what each matching webhook would receive for an event.

        Nothing is sent. Each entry carries the JSON body, its HMAC-SHA256
        signature (empty when the webhook has no secret), the status
        "simulated_not_sent" and "simulated": True.
        """
        if payload is None:
            payload = {}
        deliveries = []

        for webhook in self.webhooks.values():
            if not webhook.active:
                continue
            if event not in webhook.events and "*" not in webhook.events:
                continue

            timestamp = datetime.now().isoformat()
            body = json.dumps(
                {"event": event, "timestamp": timestamp, "payload": payload},
                sort_keys=True, default=str,
            )
            signature = webhook.sign_payload(body)

            delivery = {
                "webhook_id": webhook.id,
                "webhook_name": webhook.name,
                "url": webhook.url,
                "event": event,
                "timestamp": timestamp,
                "payload": payload,
                "body": body,
                "signature": signature,
                "signature_header": f"{SIGNATURE_HEADER}: sha256={signature}" if signature else "",
                "status": SIMULATED_STATUS,
                "simulated": True,
                "note": SIMULATED_NOTE,
            }

            webhook.delivery_count += 1
            webhook.last_delivery = timestamp
            webhook.last_status = SIMULATED_STATUS

            deliveries.append(delivery)

        # Log event
        self.event_log.append({
            "event": event,
            "timestamp": datetime.now().isoformat(),
            "webhooks_notified": len(deliveries),
            "payload_keys": list(payload.keys()) if isinstance(payload, dict) else [],
            "status": SIMULATED_STATUS,
            "simulated": True,
            "signatures": {d["webhook_id"]: d["signature"] for d in deliveries},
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
            "deliveries_sent": 0,
            "simulated": True,
            "note": SIMULATED_NOTE,
            "supported_events": self.SUPPORTED_EVENTS,
        }
