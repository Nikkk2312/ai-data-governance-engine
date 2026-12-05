"""Optional local LLM help for the two jobs rules cannot finish.

Uses Ollama (a local model server) for:
- Deciding gray-zone duplicate pairs (75-92% similar)
- Classifying job titles the rules do not recognise
- Classifying industry from website copy

The LLM is optional. Every function works without it: titles fall back to the
rule-based classifier, and gray-zone pairs go to the review queue. Whether a
model is reachable is checked once and remembered for a minute, so a missing
model costs one short connection attempt, not one per record.
"""

from __future__ import annotations

import json
import os
import re
import time

import pandas as pd

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

from engine import columns as cols
from engine.title_standardization import department_match, has_keyword, seniority_match, standardize_title

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
LLM_DISABLED = os.environ.get("FORGE_DISABLE_LLM", "").strip().lower() in ("1", "true", "yes")

_AVAILABILITY_TTL = 60.0
_availability = {"checked_at": 0.0, "available": False, "reason": "not checked yet"}

# Labels this module reports (kept stable for callers)
_SENIORITY_LABELS = {"c_level": "c-level"}
_FUNCTIONS = {"sales", "marketing", "engineering", "product", "operations", "finance", "hr",
              "executive", "customer_success", "data", "design", "legal", "support", "it"}


def llm_status(force: bool = False) -> dict:
    """Is a local model reachable? Cached for a minute."""
    now = time.monotonic()
    if not force and now - _availability["checked_at"] < _AVAILABILITY_TTL and _availability["checked_at"]:
        return {**_status_fields(), "available": _availability["available"], "reason": _availability["reason"]}

    available, reason = False, ""
    if LLM_DISABLED:
        reason = "switched off with FORGE_DISABLE_LLM"
    elif not HAS_HTTPX:
        reason = "httpx is not installed"
    else:
        try:
            resp = httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=1.5)
            if resp.status_code == 200:
                names = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(n == OLLAMA_MODEL or n.split(":")[0] == OLLAMA_MODEL.split(":")[0] for n in names):
                    available = True
                    reason = f"Ollama is running with model {OLLAMA_MODEL}"
                else:
                    reason = f"Ollama is running but model {OLLAMA_MODEL} is not pulled (run: ollama pull {OLLAMA_MODEL})"
            else:
                reason = f"Ollama answered with status {resp.status_code}"
        except Exception:
            reason = f"no Ollama server at {OLLAMA_HOST}"

    _availability.update(checked_at=now, available=available, reason=reason)
    return {**_status_fields(), "available": available, "reason": reason}


def _status_fields() -> dict:
    return {"host": OLLAMA_HOST, "model": OLLAMA_MODEL}


def llm_available() -> bool:
    return bool(llm_status()["available"])


def _call_ollama(prompt: str, model: str | None = None, temperature: float = 0.1) -> str | None:
    """Call Ollama API for LLM inference. Returns None at once when no model is reachable."""
    if not llm_available():
        return None

    model = model or OLLAMA_MODEL
    try:
        resp = httpx.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False, "options": {"temperature": temperature}},
            timeout=30.0,
        )
        if resp.status_code == 200:
            return resp.json().get("response", "")
    except Exception:
        return None

    return None


def _parse_json(response: str) -> dict | None:
    """Pull the first JSON object out of a model reply."""
    if not response:
        return None
    match = re.search(r"\{.*\}", response, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def adjudicate_match(record_a: dict, record_b: dict) -> dict:
    """Ask LLM to decide if two records are the same entity.

    Used for the gray zone (75-92% fuzzy similarity) where rules can't decide.
    Returns: {same: bool or None, confidence: float, reason: str}. ``same`` is
    None when no model is reachable or its reply could not be read; the caller
    then sends the pair to the review queue.
    """
    prompt = f"""You are a data quality expert. Determine if these two records represent the same person/company.

Record A:
{json.dumps(record_a, indent=2, default=str)}

Record B:
{json.dumps(record_b, indent=2, default=str)}

Respond ONLY with valid JSON in this exact format (no other text):
{{"same": true/false, "confidence": 0.0-1.0, "reason": "brief explanation"}}"""

    response = _call_ollama(prompt)
    if not response:
        return {"same": None, "confidence": 0.0, "reason": "LLM unavailable"}

    result = _parse_json(response)
    if result is None or not isinstance(result.get("same"), bool):
        return {"same": None, "confidence": 0.0, "reason": f"Failed to parse LLM response: {response[:100]}"}
    try:
        confidence = float(result.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "same": result["same"],
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": str(result.get("reason", "")),
    }


def classify_seniority(title: str, use_llm: bool = True) -> dict:
    """Classify a job title into seniority level and function.

    Rules first (whole-word matching on the standardized title). The LLM is
    asked only for what the rules could not decide, and only when one is
    reachable. ``source`` says which of the two produced the answer.
    """
    if not title or not isinstance(title, str) or not title.strip():
        return {"seniority": None, "function": None, "confidence": 0.0, "source": None}

    standardized = standardize_title(title)["standardized"]

    seniority = seniority_match(standardized)
    if seniority == "junior" and has_keyword(standardized, ["intern", "trainee", "apprentice"]):
        seniority = "entry"
    seniority = _SENIORITY_LABELS.get(seniority, seniority)

    function = department_match(standardized)
    confidence = 0.85 if seniority and function else 0.7 if (seniority or function) else 0.0
    source = "rules" if (seniority or function) else None

    # If rule-based didn't work, try LLM
    if use_llm and (not seniority or not function) and llm_available():
        prompt = f"""Classify this job title into seniority level and business function.

Title: "{title}"

Seniority levels: c-level, vp, director, manager, senior, mid, junior, entry
Functions: sales, marketing, engineering, product, operations, finance, hr, executive, customer_success, data

Respond ONLY with valid JSON:
{{"seniority": "level", "function": "function", "confidence": 0.0-1.0}}"""

        parsed = _parse_json(_call_ollama(prompt) or "")
        if parsed:
            llm_seniority = str(parsed.get("seniority") or "").strip().lower()
            llm_function = str(parsed.get("function") or "").strip().lower().replace(" ", "_")
            used = False
            if not seniority and llm_seniority in ("c-level", "vp", "director", "manager", "senior", "mid", "junior", "entry"):
                seniority, used = llm_seniority, True
            if not function and llm_function in _FUNCTIONS:
                function, used = llm_function, True
            if used:
                try:
                    confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.6))))
                except (TypeError, ValueError):
                    confidence = 0.6
                source = "llm" if source is None else "rules+llm"

    return {
        "seniority": seniority,
        "function": function,
        "confidence": confidence,
        "source": source,
    }


def classify_industry(website_text: str, company_name: str | None = None) -> dict:
    """Classify company industry from website copy using LLM."""
    if not website_text:
        return {"industry": None, "confidence": 0.0}

    context = f"Company: {company_name}\n" if company_name else ""
    prompt = f"""{context}Based on this website text, classify the company's industry.

Website text (first 500 chars): "{website_text[:500]}"

Industries: SaaS, Fintech, E-commerce, Healthcare/Biotech, Enterprise Software, Cybersecurity, AI/ML, EdTech, MarTech, HR Tech, Legal Tech, Real Estate Tech, Manufacturing, Consulting, Agency, Media/Publishing, Telecommunications, Energy, Transportation/Logistics, Retail, Financial Services, Insurance

Respond ONLY with valid JSON:
{{"industry": "industry name", "confidence": 0.0-1.0, "reasoning": "brief"}}"""

    parsed = _parse_json(_call_ollama(prompt) or "")
    if not parsed:
        return {"industry": None, "confidence": 0.0}
    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    return {"industry": parsed.get("industry"), "confidence": confidence}


def adjudicate_fuzzy_pairs(
    df: pd.DataFrame,
    pairs: list[dict],
    display_fields: list[str] | None = None,
) -> list[dict]:
    """Run LLM adjudication on a list of fuzzy match pairs.

    Returns enriched pairs with LLM decision.
    """
    display_fields = display_fields or ["first_name", "last_name", "email", "company", "domain_canonical", "title"]
    adjudicated = []

    for pair in pairs:
        idx_a = pair["record_a"]
        idx_b = pair["record_b"]

        record_a = {f: str(df.at[idx_a, f]) for f in display_fields if f in df.columns and cols.is_filled(df.at[idx_a, f])}
        record_b = {f: str(df.at[idx_b, f]) for f in display_fields if f in df.columns and cols.is_filled(df.at[idx_b, f])}

        decision = adjudicate_match(record_a, record_b)
        pair_result = {**pair, **decision}
        adjudicated.append(pair_result)

    return adjudicated


def classify_titles_batch(df: pd.DataFrame, title_col: str = "title") -> pd.DataFrame:
    """Classify job titles in batch, adding seniority and function columns.

    Each distinct title is classified once. ``df.attrs["classify"]`` reports how
    many titles the rules handled, how many needed the LLM, and whether an LLM
    was reachable at all.
    """
    df = df.copy()
    if title_col not in df.columns:
        title_col = cols.title_column(df)

    seniority, function, confidence = [], [], []
    counts = {"titles": 0, "by_rules": 0, "by_llm": 0, "unclassified": 0}
    cache: dict[str, dict] = {}

    for idx in df.index:
        title = cols.text(df.at[idx, title_col]) if title_col else ""
        if not title:
            seniority.append(None)
            function.append(None)
            confidence.append(None)
            continue

        if title not in cache:
            cache[title] = classify_seniority(title)
        result = cache[title]
        counts["titles"] += 1
        if result["seniority"] is None and result["function"] is None:
            counts["unclassified"] += 1
        elif result["source"] and "llm" in result["source"]:
            counts["by_llm"] += 1
        else:
            counts["by_rules"] += 1
        seniority.append(result["seniority"])
        function.append(result["function"])
        confidence.append(result["confidence"])

    df["seniority"] = pd.Series(seniority, index=df.index, dtype=object)
    df["job_function"] = pd.Series(function, index=df.index, dtype=object)
    df["title_confidence"] = pd.Series(confidence, index=df.index, dtype=object)

    status = llm_status()
    df.attrs["classify"] = {
        **counts,
        "title_column": title_col,
        "llm": "on" if status["available"] else "off",
        "note": ("Rules classified the titles; the local LLM helped with the ones rules could not decide."
                 if status["available"] else
                 f"Rule-based classification only. Optional LLM step is off: {status['reason']}."),
    }
    return df
