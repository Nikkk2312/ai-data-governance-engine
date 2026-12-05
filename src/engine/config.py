"""Configuration: built-in defaults, overridden by a YAML file.

The defaults live here so the engine works when it is installed as a package
and ``config/default.yaml`` is not on disk. A YAML file only needs to list the
settings it changes.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

REPO_CONFIG = Path(__file__).resolve().parent.parent.parent / "config" / "default.yaml"


class ConfigError(ValueError):
    """The configuration file is missing or cannot be read. The message is safe to show."""


DEFAULTS: dict = {
    "ingestion": {"supported_formats": ["csv", "json", "xlsx"], "encoding": "utf-8", "sample_size": None},
    "normalization": {
        "email": {"lowercase": True, "strip_whitespace": True, "remove_plus_tags": True},
        "domain": {"strip_protocol": True, "strip_www": True, "strip_path": True, "strip_utm": True},
        "company_name": {
            "remove_suffixes": ["inc", "inc.", "llc", "ltd", "ltd.", "corp", "corp.", "co", "co.",
                                "plc", "gmbh", "ag", "sa", "pty", "limited"],
            "lowercase_for_matching": True,
        },
        "names": {"proper_case": True, "fix_all_caps": True},
        "country": {"standardize": True, "infer_from_email_tld": True},
        "phone": {"default_region": "US", "format": "e164"},
        "job_title": {"expand_abbreviations": True, "standardize_case": True},
    },
    "deduplication": {
        "exact_match_fields": ["email_normalized"],
        "fuzzy": {
            "enabled": True,
            "auto_merge_threshold": 92,
            "review_threshold": 75,
            "algorithm": "token_sort_ratio",
            "llm_min_confidence": 0.8,
            "max_review_pairs": 2000,
        },
        "survivorship": {"strategy": "most_complete", "date_fields": ["last_modified", "updated_at", "created_at"]},
        "lead_to_account": {"enabled": True, "domain_field": "domain_canonical",
                            "company_field": "company_clean", "threshold": 80},
    },
    "scoring": {
        "rubric": {
            "completeness": {"weight": 0.30,
                             "required_fields": ["email", "first_name", "last_name", "company", "domain"],
                             "bonus_fields": ["phone", "title", "industry", "city", "country"]},
            "consistency": {"weight": 0.25,
                            "checks": ["email_format", "domain_format", "phone_format", "name_casing"]},
            "connectedness": {"weight": 0.25,
                              "checks": ["has_company_match", "email_domain_matches_company", "has_enrichment_source"]},
            "currentness": {"weight": 0.20, "stale_threshold_days": 90,
                            "date_fields": ["last_modified", "updated_at", "created_at"]},
        },
        "tiers": {
            "ai_ready": {"min_score": 0.80, "label": "AI-Ready"},
            "needs_work": {"min_score": 0.50, "label": "Needs Work"},
            "not_ready": {"min_score": 0.0, "label": "Not AI-Ready"},
        },
    },
    "icp": {
        "company_size": {"weight": 0.20, "ideal_range": [50, 5000], "scoring": "range"},
        "seniority": {"weight": 0.25, "ideal_values": ["C-Level", "VP", "Director"],
                      "partial_values": ["Senior", "Manager"], "scoring": "categorical"},
        "department": {"weight": 0.20, "ideal_values": ["Sales", "Marketing", "Revenue Operations", "Growth"],
                       "partial_values": ["Operations", "Business Development", "Product"],
                       "scoring": "categorical"},
        "email_quality": {"weight": 0.15, "scoring": "deliverability"},
        "data_completeness": {"weight": 0.10, "min_fields": 7, "scoring": "completeness"},
        "domain_presence": {"weight": 0.10, "scoring": "boolean"},
    },
    "compliance": {"pii_detection": True, "gdpr_flagging": True, "ccpa_flagging": True,
                   "auto_mask_high_risk": False, "masking_method": "hash"},
    "validation": {"rules": [], "skip_smtp": True, "check_email_security": True},
    "enrichment": {"wikidata": True, "budget_seconds": 45},
    "health": {"weights": {"completeness": 0.25, "validity": 0.25, "uniqueness": 0.20,
                           "freshness": 0.15, "compliance": 0.15}},
    "reporting": {"output_format": "terminal", "show_field_breakdown": True, "show_duplicate_clusters": True},
}


def _merge(base: dict, override: dict) -> dict:
    """Deep merge: values in ``override`` win, nested dicts are merged key by key."""
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(config_path: str | Path | None = None) -> dict:
    """Load the configuration.

    Order: built-in defaults, then ``config/default.yaml`` if the repo copy is
    there (or the file named by the FORGE_CONFIG environment variable), then
    ``config_path`` when one is given. A path that was asked for but does not
    exist, or holds invalid YAML, raises ``ConfigError`` with a plain message.
    """
    config = copy.deepcopy(DEFAULTS)

    base = os.environ.get("FORGE_CONFIG")
    base_path = Path(base) if base else REPO_CONFIG
    if base and not base_path.exists():
        raise ConfigError(f"FORGE_CONFIG points to a file that does not exist: {base_path}")
    if base_path.exists():
        config = _merge(config, _read_yaml(base_path))

    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise ConfigError(f"Config file not found: {path}")
        config = _merge(config, _read_yaml(path))

    return config


def _read_yaml(path: Path) -> dict:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file is not valid YAML ({path}): {exc}") from None
    except OSError as exc:
        raise ConfigError(f"Config file could not be read ({path}): {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file must hold settings as key: value pairs ({path})")
    return data
