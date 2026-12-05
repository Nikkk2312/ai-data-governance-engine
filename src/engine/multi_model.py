"""Multi-model registry: a list of model configurations and usage counts.

This module stores which models are configured, which one is the default and
the usage numbers a caller reports. Nothing here calls a model or an endpoint.
"""

from __future__ import annotations

from datetime import datetime
from collections import defaultdict


class MultiModelManager:
    """Keeps a registry of model configurations and the usage reported for them."""

    def __init__(self):
        self.models: dict[str, dict] = {}
        self.default_model: str = ""
        self.usage_log: list[dict] = []
        self.model_stats: dict[str, dict] = defaultdict(
            lambda: {"calls": 0, "tokens_used": 0, "errors": 0, "avg_latency_ms": 0}
        )
        self._init_default_models()

    def _init_default_models(self):
        self.models = {
            "ollama_llama": {
                "id": "ollama_llama",
                "name": "Ollama Llama 3",
                "provider": "ollama",
                "model_id": "llama3",
                "endpoint": "http://localhost:11434/api/generate",
                "type": "local",
                "capabilities": ["text_generation", "classification", "extraction"],
                "cost_per_1k_tokens": 0.0,
                "max_tokens": 4096,
                "active": True,
            },
            "ollama_mistral": {
                "id": "ollama_mistral",
                "name": "Ollama Mistral",
                "provider": "ollama",
                "model_id": "mistral",
                "endpoint": "http://localhost:11434/api/generate",
                "type": "local",
                "capabilities": ["text_generation", "classification"],
                "cost_per_1k_tokens": 0.0,
                "max_tokens": 4096,
                "active": True,
            },
            "openai_gpt4": {
                "id": "openai_gpt4",
                "name": "OpenAI GPT-4",
                "provider": "openai",
                "model_id": "gpt-4",
                "endpoint": "https://api.openai.com/v1/chat/completions",
                "type": "cloud",
                "capabilities": ["text_generation", "classification", "extraction", "reasoning"],
                "cost_per_1k_tokens": 0.03,
                "max_tokens": 8192,
                "active": False,
                "requires_api_key": True,
            },
            "anthropic_claude": {
                "id": "anthropic_claude",
                "name": "Anthropic Claude",
                "provider": "anthropic",
                "model_id": "claude-sonnet-4-6",
                "endpoint": "https://api.anthropic.com/v1/messages",
                "type": "cloud",
                "capabilities": ["text_generation", "classification", "extraction", "reasoning"],
                "cost_per_1k_tokens": 0.015,
                "max_tokens": 8192,
                "active": False,
                "requires_api_key": True,
            },
            "openai_gpt35": {
                "id": "openai_gpt35",
                "name": "OpenAI GPT-3.5 Turbo",
                "provider": "openai",
                "model_id": "gpt-3.5-turbo",
                "endpoint": "https://api.openai.com/v1/chat/completions",
                "type": "cloud",
                "capabilities": ["text_generation", "classification"],
                "cost_per_1k_tokens": 0.002,
                "max_tokens": 4096,
                "active": False,
                "requires_api_key": True,
            },
        }
        self.default_model = "ollama_llama"

    def add_model(self, model_id: str, name: str, provider: str,
                  endpoint: str, model_name: str,
                  model_type: str = "cloud", capabilities: list[str] = None,
                  cost_per_1k: float = 0.0, max_tokens: int = 4096) -> dict:
        """Register a new model."""
        self.models[model_id] = {
            "id": model_id,
            "name": name,
            "provider": provider,
            "model_id": model_name,
            "endpoint": endpoint,
            "type": model_type,
            "capabilities": capabilities or ["text_generation"],
            "cost_per_1k_tokens": cost_per_1k,
            "max_tokens": max_tokens,
            "active": True,
        }
        return self.models[model_id]

    def set_default(self, model_id: str) -> dict:
        if model_id not in self.models:
            return {"error": "Model not found"}
        self.default_model = model_id
        return {"default_model": model_id}

    def get_model(self, model_id: str = None, capability: str = None) -> dict:
        """Get model config. If capability specified, find best match."""
        if model_id:
            return self.models.get(model_id, {"error": "Not found"})

        if capability:
            for mid, model in self.models.items():
                if model["active"] and capability in model.get("capabilities", []):
                    return model
            return {"error": f"No active model with capability: {capability}"}

        return self.models.get(self.default_model, {"error": "No default model"})

    def list_models(self, active_only: bool = False) -> list[dict]:
        models = list(self.models.values())
        if active_only:
            models = [m for m in models if m.get("active")]
        return models

    def activate_model(self, model_id: str) -> dict:
        if model_id not in self.models:
            return {"error": "Not found"}
        self.models[model_id]["active"] = True
        return {"activated": model_id}

    def deactivate_model(self, model_id: str) -> dict:
        if model_id not in self.models:
            return {"error": "Not found"}
        self.models[model_id]["active"] = False
        return {"deactivated": model_id}

    def record_usage(self, model_id: str, tokens: int = 0,
                     latency_ms: int = 0, success: bool = True) -> dict:
        """Record model usage for tracking."""
        self.model_stats[model_id]["calls"] += 1
        self.model_stats[model_id]["tokens_used"] += tokens
        if not success:
            self.model_stats[model_id]["errors"] += 1

        # Running average latency
        stats = self.model_stats[model_id]
        stats["avg_latency_ms"] = round(
            (stats["avg_latency_ms"] * (stats["calls"] - 1) + latency_ms) / stats["calls"]
        )

        entry = {
            "model_id": model_id,
            "tokens": tokens,
            "latency_ms": latency_ms,
            "success": success,
            "timestamp": datetime.now().isoformat(),
        }
        self.usage_log.append(entry)
        return entry

    def get_usage_stats(self) -> dict:
        return {
            "model_stats": dict(self.model_stats),
            "total_calls": sum(s["calls"] for s in self.model_stats.values()),
            "total_tokens": sum(s["tokens_used"] for s in self.model_stats.values()),
            "total_cost": sum(
                s["tokens_used"] / 1000 * self.models.get(mid, {}).get("cost_per_1k_tokens", 0)
                for mid, s in self.model_stats.items()
            ),
        }

    def get_stats(self) -> dict:
        return {
            "total_models": len(self.models),
            "active_models": sum(1 for m in self.models.values() if m.get("active")),
            "default_model": self.default_model,
            "local_models": sum(1 for m in self.models.values() if m.get("type") == "local"),
            "cloud_models": sum(1 for m in self.models.values() if m.get("type") == "cloud"),
        }
