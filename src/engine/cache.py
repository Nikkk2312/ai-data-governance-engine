"""Verification result caching — avoid re-verifying recently checked records."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta


class VerificationCache:
    """Cache verification results with configurable TTL.

    Stores email verification, DNS checks, enrichment results, etc.
    Default TTL: 7 days for email verification, 24h for DNS, 30 days for enrichment.
    """

    DEFAULT_TTLS = {
        "email_verification": timedelta(days=7),
        "dns_check": timedelta(hours=24),
        "enrichment": timedelta(days=30),
        "dmarc_check": timedelta(days=7),
        "phone_verification": timedelta(days=14),
        "tech_stack": timedelta(days=7),
        "domain_info": timedelta(days=3),
    }

    def __init__(self, default_ttl: timedelta = None):
        self._store: dict[str, dict] = {}
        self._default_ttl = default_ttl or timedelta(days=7)
        self._stats = {"hits": 0, "misses": 0, "sets": 0, "evictions": 0}

    def _make_key(self, category: str, identifier: str) -> str:
        """Create a cache key from category + identifier."""
        raw = f"{category}:{identifier.strip().lower()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def get(self, category: str, identifier: str) -> dict | None:
        """Get a cached result. Returns None if not found or expired."""
        key = self._make_key(category, identifier)
        entry = self._store.get(key)

        if entry is None:
            self._stats["misses"] += 1
            return None

        # Check expiration
        expires_at = datetime.fromisoformat(entry["expires_at"])
        if datetime.now() > expires_at:
            del self._store[key]
            self._stats["misses"] += 1
            self._stats["evictions"] += 1
            return None

        self._stats["hits"] += 1
        return entry["result"]

    def set(self, category: str, identifier: str, result: dict, ttl: timedelta = None) -> None:
        """Store a verification result in cache."""
        key = self._make_key(category, identifier)
        effective_ttl = ttl or self.DEFAULT_TTLS.get(category, self._default_ttl)

        self._store[key] = {
            "category": category,
            "identifier": identifier.strip().lower(),
            "result": result,
            "cached_at": datetime.now().isoformat(),
            "expires_at": (datetime.now() + effective_ttl).isoformat(),
        }
        self._stats["sets"] += 1

    def invalidate(self, category: str, identifier: str) -> bool:
        """Manually invalidate a cached entry."""
        key = self._make_key(category, identifier)
        if key in self._store:
            del self._store[key]
            return True
        return False

    def invalidate_category(self, category: str) -> int:
        """Invalidate all entries in a category."""
        keys_to_remove = [
            k for k, v in self._store.items() if v.get("category") == category
        ]
        for k in keys_to_remove:
            del self._store[k]
        return len(keys_to_remove)

    def cleanup_expired(self) -> int:
        """Remove all expired entries. Returns count of removed items."""
        now = datetime.now()
        expired_keys = [
            k for k, v in self._store.items()
            if datetime.fromisoformat(v["expires_at"]) < now
        ]
        for k in expired_keys:
            del self._store[k]
        self._stats["evictions"] += len(expired_keys)
        return len(expired_keys)

    def get_stats(self) -> dict:
        """Get cache statistics."""
        total_requests = self._stats["hits"] + self._stats["misses"]
        return {
            "total_entries": len(self._store),
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "hit_rate": round(self._stats["hits"] / total_requests, 3) if total_requests > 0 else 0,
            "sets": self._stats["sets"],
            "evictions": self._stats["evictions"],
        }

    def get_cached_entries(self, category: str = None) -> list[dict]:
        """List cached entries, optionally filtered by category."""
        entries = []
        for entry in self._store.values():
            if category and entry.get("category") != category:
                continue
            entries.append({
                "category": entry["category"],
                "identifier": entry["identifier"],
                "cached_at": entry["cached_at"],
                "expires_at": entry["expires_at"],
            })
        return entries

    def bulk_get(self, category: str, identifiers: list[str]) -> tuple[dict[str, dict], list[str]]:
        """Bulk lookup — returns (cached_results, uncached_identifiers)."""
        cached = {}
        uncached = []
        for identifier in identifiers:
            result = self.get(category, identifier)
            if result is not None:
                cached[identifier] = result
            else:
                uncached.append(identifier)
        return cached, uncached

    def bulk_set(self, category: str, results: dict[str, dict], ttl: timedelta = None) -> int:
        """Bulk store results. Returns count stored."""
        count = 0
        for identifier, result in results.items():
            self.set(category, identifier, result, ttl)
            count += 1
        return count
