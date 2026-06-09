"""Address standardization — normalize addresses to canonical format."""

from __future__ import annotations

import re

import pandas as pd

# US state mappings
STATE_ABBREVS = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR",
    "california": "CA", "colorado": "CO", "connecticut": "CT", "delaware": "DE",
    "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS",
    "kentucky": "KY", "louisiana": "LA", "maine": "ME", "maryland": "MD",
    "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC",
    "south dakota": "SD", "tennessee": "TN", "texas": "TX", "utah": "UT",
    "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY", "district of columbia": "DC",
}

# Canadian province mappings
PROVINCE_ABBREVS = {
    "ontario": "ON", "quebec": "QC", "british columbia": "BC", "alberta": "AB",
    "manitoba": "MB", "saskatchewan": "SK", "nova scotia": "NS",
    "new brunswick": "NB", "newfoundland and labrador": "NL",
    "prince edward island": "PE", "northwest territories": "NT",
    "yukon": "YT", "nunavut": "NU",
}

# Street suffix standardization
STREET_SUFFIXES = {
    "street": "St", "st": "St", "str": "St",
    "avenue": "Ave", "ave": "Ave", "av": "Ave",
    "boulevard": "Blvd", "blvd": "Blvd",
    "drive": "Dr", "dr": "Dr", "drv": "Dr",
    "road": "Rd", "rd": "Rd",
    "lane": "Ln", "ln": "Ln",
    "court": "Ct", "ct": "Ct",
    "circle": "Cir", "cir": "Cir",
    "place": "Pl", "pl": "Pl",
    "terrace": "Ter", "ter": "Ter",
    "way": "Way",
    "highway": "Hwy", "hwy": "Hwy",
    "parkway": "Pkwy", "pkwy": "Pkwy",
    "trail": "Trl", "trl": "Trl",
    "square": "Sq", "sq": "Sq",
}

# Directional standardization
DIRECTIONALS = {
    "north": "N", "south": "S", "east": "E", "west": "W",
    "northeast": "NE", "northwest": "NW", "southeast": "SE", "southwest": "SW",
    "n": "N", "s": "S", "e": "E", "w": "W",
    "ne": "NE", "nw": "NW", "se": "SE", "sw": "SW",
    "n.": "N", "s.": "S", "e.": "E", "w.": "W",
}

# Unit type standardization
UNIT_TYPES = {
    "apartment": "Apt", "apt": "Apt", "apt.": "Apt",
    "suite": "Ste", "ste": "Ste", "ste.": "Ste",
    "unit": "Unit", "un": "Unit",
    "floor": "Fl", "fl": "Fl",
    "room": "Rm", "rm": "Rm",
    "building": "Bldg", "bldg": "Bldg",
    "#": "#",
}


def standardize_address(address: str) -> dict:
    """Standardize a single address string."""
    if not address or not address.strip():
        return {"standardized": "", "changes": []}

    original = address.strip()
    result = original
    changes = []

    # Remove extra whitespace
    result = re.sub(r'\s+', ' ', result).strip()
    if result != original:
        changes.append("removed_extra_whitespace")

    # Standardize directionals
    words = result.split()
    new_words = []
    for word in words:
        lower = word.lower().rstrip('.')
        if lower in DIRECTIONALS:
            new_words.append(DIRECTIONALS[lower])
            if word != DIRECTIONALS[lower]:
                changes.append(f"directional: {word} -> {DIRECTIONALS[lower]}")
        else:
            new_words.append(word)
    result = ' '.join(new_words)

    # Standardize street suffixes (last word or second-to-last if followed by directional)
    words = result.split()
    for i, word in enumerate(words):
        lower = word.lower().rstrip('.,')
        if lower in STREET_SUFFIXES:
            std = STREET_SUFFIXES[lower]
            if word.rstrip('.,') != std:
                words[i] = std
                changes.append(f"suffix: {word} -> {std}")
    result = ' '.join(words)

    # Standardize unit types
    words = result.split()
    new_words = []
    for word in words:
        lower = word.lower().rstrip('.,')
        if lower in UNIT_TYPES:
            std = UNIT_TYPES[lower]
            new_words.append(std)
            if word.rstrip('.,') != std:
                changes.append(f"unit_type: {word} -> {std}")
        else:
            new_words.append(word)
    result = ' '.join(new_words)

    # Remove trailing periods
    result = re.sub(r'\.(\s|$)', r'\1', result).strip()

    return {"standardized": result, "changes": changes}


def standardize_state(state: str) -> str:
    """Standardize a state/province to its abbreviation."""
    if not state or not state.strip():
        return state or ""

    clean = state.strip().lower()

    # Already abbreviated
    if len(clean) == 2:
        return clean.upper()

    # Check US states
    if clean in STATE_ABBREVS:
        return STATE_ABBREVS[clean]

    # Check Canadian provinces
    if clean in PROVINCE_ABBREVS:
        return PROVINCE_ABBREVS[clean]

    return state.strip()


def standardize_zip(zipcode: str) -> str:
    """Standardize US/Canadian postal codes."""
    if not zipcode:
        return ""

    clean = str(zipcode).strip()

    # US ZIP: ensure 5 digits (pad with leading zeros)
    if re.match(r'^\d{1,5}$', clean):
        return clean.zfill(5)

    # US ZIP+4
    if re.match(r'^\d{5}-?\d{4}$', clean):
        digits = re.sub(r'\D', '', clean)
        return f"{digits[:5]}-{digits[5:]}"

    # Canadian postal code: A1A 1A1
    canadian = re.sub(r'\s+', '', clean).upper()
    if re.match(r'^[A-Z]\d[A-Z]\d[A-Z]\d$', canadian):
        return f"{canadian[:3]} {canadian[3:]}"

    return clean


def standardize_addresses_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize all address-related columns in a DataFrame."""
    df = df.copy()
    stats = {"columns_processed": [], "total_changes": 0}

    # Find and standardize address columns
    for col in df.columns:
        col_lower = col.lower()

        if any(x in col_lower for x in ["address", "street", "addr"]):
            results = df[col].apply(lambda x: standardize_address(str(x)) if pd.notna(x) else {"standardized": x, "changes": []})
            df[col] = results.apply(lambda x: x["standardized"])
            changes = sum(len(r["changes"]) for r in results)
            stats["columns_processed"].append(col)
            stats["total_changes"] += changes

        elif "state" in col_lower or "province" in col_lower:
            original = df[col].copy()
            df[col] = df[col].apply(lambda x: standardize_state(str(x)) if pd.notna(x) else x)
            changed = (original != df[col]).sum()
            stats["columns_processed"].append(col)
            stats["total_changes"] += int(changed)

        elif "zip" in col_lower or "postal" in col_lower:
            original = df[col].copy()
            df[col] = df[col].apply(lambda x: standardize_zip(str(x)) if pd.notna(x) else x)
            changed = (original != df[col]).sum()
            stats["columns_processed"].append(col)
            stats["total_changes"] += int(changed)

    stats["records_processed"] = len(df)
    return df, stats
