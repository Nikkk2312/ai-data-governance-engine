"""API key authentication and rate limiting middleware."""

from __future__ import annotations

import hashlib
import secrets
import time
from datetime import datetime, timedelta
from collections import defaultdict


class APIKeyManager:
    """Manages API keys for authentication."""

    def __init__(self):
        self.keys: dict[str, dict] = {}  # key_hash -> metadata

    def create_key(self, name: str, scopes: list[str] = None,
                   rate_limit: int = 100, expires_in_days: int = None) -> str:
        """Create a new API key. Returns the key (only shown once)."""
        raw_key = f"gdge_{secrets.token_urlsafe(32)}"
        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

        self.keys[key_hash] = {
            "name": name,
            "scopes": scopes or ["read", "write"],
            "rate_limit": rate_limit,  # requests per minute
            "created_at": datetime.now().isoformat(),
            "expires_at": (datetime.now() + timedelta(days=expires_in_days)).isoformat() if expires_in_days else None,
            "last_used": None,
            "request_count": 0,
            "active": True,
        }

        return raw_key

    def validate_key(self, raw_key: str) -> tuple[bool, dict | None]:
        """Validate an API key. Returns (is_valid, key_metadata)."""
        if not raw_key:
            return False, None

        key_hash = hashlib.sha256(raw_key.encode()).hexdigest()
        key_data = self.keys.get(key_hash)

        if not key_data:
            return False, None

        if not key_data["active"]:
            return False, {"error": "Key is deactivated"}

        if key_data.get("expires_at"):
            if datetime.now() > datetime.fromisoformat(key_data["expires_at"]):
                return False, {"error": "Key has expired"}

        # Update usage
        key_data["last_used"] = datetime.now().isoformat()
        key_data["request_count"] += 1

        return True, key_data

    def revoke_key(self, name: str) -> bool:
        """Revoke/deactivate a key by name."""
        for key_data in self.keys.values():
            if key_data["name"] == name:
                key_data["active"] = False
                return True
        return False

    def list_keys(self) -> list[dict]:
        """List all keys (without the actual key values)."""
        return [
            {
                "name": v["name"],
                "scopes": v["scopes"],
                "active": v["active"],
                "created_at": v["created_at"],
                "expires_at": v.get("expires_at"),
                "last_used": v["last_used"],
                "request_count": v["request_count"],
            }
            for v in self.keys.values()
        ]


class RateLimiter:
    """Token bucket rate limiter."""

    def __init__(self, default_limit: int = 60, window_seconds: int = 60):
        self.default_limit = default_limit
        self.window_seconds = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, identifier: str, limit: int = None) -> tuple[bool, dict]:
        """Check if request is allowed under rate limit.

        Returns (allowed, info dict with remaining/reset).
        """
        effective_limit = limit or self.default_limit
        now = time.time()
        window_start = now - self.window_seconds

        # Clean old requests
        self._requests[identifier] = [
            t for t in self._requests[identifier] if t > window_start
        ]

        current_count = len(self._requests[identifier])
        remaining = max(0, effective_limit - current_count)

        if current_count >= effective_limit:
            # Find when the oldest request in window expires
            oldest = min(self._requests[identifier]) if self._requests[identifier] else now
            reset_in = int(oldest + self.window_seconds - now)
            return False, {
                "allowed": False,
                "limit": effective_limit,
                "remaining": 0,
                "reset_in_seconds": max(0, reset_in),
            }

        # Allow and record
        self._requests[identifier].append(now)
        return True, {
            "allowed": True,
            "limit": effective_limit,
            "remaining": remaining - 1,
            "reset_in_seconds": self.window_seconds,
        }

    def get_usage(self, identifier: str) -> dict:
        """Get current usage for an identifier."""
        now = time.time()
        window_start = now - self.window_seconds
        current = [t for t in self._requests.get(identifier, []) if t > window_start]
        return {
            "identifier": identifier,
            "requests_in_window": len(current),
            "limit": self.default_limit,
            "remaining": max(0, self.default_limit - len(current)),
        }
