"""LLM adjudication for gray-zone fuzzy matches and classification tasks.

Uses Ollama (local LLM) for:
- Fuzzy match adjudication (75-92% similarity zone)
- Job title → seniority/function classification
- Industry classification from website copy
"""

from __future__ import annotations

import json
import os

import pandas as pd

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")


def _call_ollama(prompt: str, model: str | None = None, temperature: float = 0.1) -> str | None:
    """Call Ollama API for LLM inference."""
    if not HAS_HTTPX:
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


def adjudicate_match(record_a: dict, record_b: dict) -> dict:
    """Ask LLM to decide if two records are the same entity.

    Used for the gray zone (75-92% fuzzy similarity) where rules can't decide.
    Returns: {same: bool, confidence: float, reason: str}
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

    try:
        # Extract JSON from response
        json_match = response.strip()
        if "```" in json_match:
            json_match = json_match.split("```")[1].strip()
            if json_match.startswith("json"):
                json_match = json_match[4:].strip()
        result = json.loads(json_match)
        return {
            "same": bool(result.get("same")),
            "confidence": float(result.get("confidence", 0.0)),
            "reason": str(result.get("reason", "")),
        }
    except (json.JSONDecodeError, ValueError, KeyError):
        return {"same": None, "confidence": 0.0, "reason": f"Failed to parse LLM response: {response[:100]}"}


def classify_seniority(title: str) -> dict:
    """Classify a job title into seniority level and function."""
    if not title or not isinstance(title, str):
        return {"seniority": None, "function": None, "confidence": 0.0}

    # Rule-based fast path for clear cases
    title_lower = title.lower().strip()

    # Seniority rules
    seniority_map = {
        "c-level": ["chief ", "chief-"],
        "vp": ["vp ", "vp,", "vice president", "v.p."],
        "director": ["director", "head of"],
        "manager": ["manager", "mgr"],
        "senior": ["senior", "sr.", "sr ", "lead "],
        "mid": ["specialist", "analyst", "consultant"],
        "junior": ["junior", "jr.", "associate", "coordinator", "assistant"],
        "entry": ["intern", "trainee", "apprentice"],
    }

    function_map = {
        "sales": ["sales", "account executive", "ae", "business development", "bdr", "sdr"],
        "marketing": ["marketing", "growth", "demand gen", "content", "brand", "seo", "sem"],
        "engineering": ["engineer", "developer", "software", "devops", "sre", "architect"],
        "product": ["product", "pm", "product manager"],
        "operations": ["operations", "ops", "revops", "revenue operations"],
        "finance": ["finance", "accounting", "controller", "treasury"],
        "hr": ["hr", "human resources", "people", "talent", "recruiting"],
        "executive": ["ceo", "cto", "cfo", "cmo", "founder", "co-founder", "president"],
        "customer_success": ["customer success", "cs", "account manager", "csm"],
        "data": ["data", "analytics", "bi", "insights"],
    }

    detected_seniority = None
    detected_function = None

    # Exact match for C-level abbreviations (must be whole word, not substring)
    c_level_exact = ["ceo", "cto", "cfo", "cmo", "coo", "cro", "cpo"]
    title_words = title_lower.replace(",", " ").replace("/", " ").split()
    if any(w in c_level_exact for w in title_words):
        detected_seniority = "c-level"

    if not detected_seniority:
        for level, keywords in seniority_map.items():
            if any(kw in title_lower for kw in keywords):
                detected_seniority = level
                break

    for func, keywords in function_map.items():
        if any(kw in title_lower for kw in keywords):
            detected_function = func
            break

    confidence = 0.85 if detected_seniority else 0.0

    # If rule-based didn't work, try LLM
    if not detected_seniority or not detected_function:
        prompt = f"""Classify this job title into seniority level and business function.

Title: "{title}"

Seniority levels: c-level, vp, director, manager, senior, mid, junior, entry
Functions: sales, marketing, engineering, product, operations, finance, hr, executive, customer_success, data

Respond ONLY with valid JSON:
{{"seniority": "level", "function": "function", "confidence": 0.0-1.0}}"""

        response = _call_ollama(prompt)
        if response:
            try:
                json_str = response.strip()
                if "```" in json_str:
                    json_str = json_str.split("```")[1].strip()
                    if json_str.startswith("json"):
                        json_str = json_str[4:].strip()
                parsed = json.loads(json_str)
                if not detected_seniority:
                    detected_seniority = parsed.get("seniority")
                if not detected_function:
                    detected_function = parsed.get("function")
                confidence = float(parsed.get("confidence", 0.6))
            except (json.JSONDecodeError, ValueError):
                pass

    return {
        "seniority": detected_seniority,
        "function": detected_function,
        "confidence": confidence,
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

    response = _call_ollama(prompt)
    if not response:
        return {"industry": None, "confidence": 0.0}

    try:
        json_str = response.strip()
        if "```" in json_str:
            json_str = json_str.split("```")[1].strip()
            if json_str.startswith("json"):
                json_str = json_str[4:].strip()
        parsed = json.loads(json_str)
        return {
            "industry": parsed.get("industry"),
            "confidence": float(parsed.get("confidence", 0.5)),
        }
    except (json.JSONDecodeError, ValueError):
        return {"industry": None, "confidence": 0.0}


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

        record_a = {f: str(df.at[idx_a, f]) for f in display_fields if f in df.columns and pd.notna(df.at[idx_a, f])}
        record_b = {f: str(df.at[idx_b, f]) for f in display_fields if f in df.columns and pd.notna(df.at[idx_b, f])}

        decision = adjudicate_match(record_a, record_b)
        pair_result = {**pair, **decision}
        adjudicated.append(pair_result)

    return adjudicated


def classify_titles_batch(df: pd.DataFrame, title_col: str = "title") -> pd.DataFrame:
    """Classify job titles in batch, adding seniority and function columns."""
    df = df.copy()
    df["seniority"] = None
    df["job_function"] = None
    df["title_confidence"] = None

    for idx in range(len(df)):
        title = df.at[idx, title_col] if title_col in df.columns else None
        if pd.isna(title) or not title:
            continue

        result = classify_seniority(str(title))
        df.at[idx, "seniority"] = result["seniority"]
        df.at[idx, "job_function"] = result["function"]
        df.at[idx, "title_confidence"] = result["confidence"]

    return df
