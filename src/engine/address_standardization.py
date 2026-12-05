"""Address standardization: street suffixes, directionals, unit words, states and postal codes.

Rules follow common US postal style. They are applied by position, not to
every word: one street suffix per street line, a directional only next to the
house number or the suffix, a unit word only next to its number. City names,
state codes and commas are left alone. Nothing is looked up or verified.
"""

from __future__ import annotations

import re

import pandas as pd

from engine.columns import country_columns, is_filled, text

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

_REGION_CODES = set(STATE_ABBREVS.values()) | set(PROVINCE_ABBREVS.values())

# US states and territories whose ZIP codes start with 0. Only these can lose
# a leading zero when a file is read as numbers.
_ZERO_ZIP_STATES = {"CT", "MA", "ME", "NH", "NJ", "NY", "PR", "RI", "VT", "VI"}

_US_NAMES = {"us", "usa", "u s", "u s a", "united states", "united states of america", "america"}

_HOUSE_NUMBER = re.compile(r"^\d+[A-Za-z]?(?:[-/]\d+[A-Za-z]?)?$")
_ZIP_LIKE = re.compile(r"^\d{5}(?:-\d{4})?$")
_ORDINAL = re.compile(r"^(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|ground|top)$", re.IGNORECASE)
_PO_BOX = re.compile(r"\b(?:P\.?\s*O\.?|Post\s+Office)\s*Box\b", re.IGNORECASE)


def _key(word: str) -> str:
    return word.lower().rstrip(".,;")


def _is_unit_id(word: str) -> bool:
    """True for what follows a unit word: "4", "200", "4B", "A", "#5"."""
    bare = word.strip(".,;#")
    return bool(bare) and (any(ch.isdigit() for ch in bare) or (len(bare) == 1 and bare.isalpha()))


def _starts_with_house_number(words: list[str]) -> bool:
    return len(words) >= 2 and bool(_HOUSE_NUMBER.match(words[0]))


def _standardize_words(words: list[str], bare_street: bool, changes: list[str]) -> list[str]:
    """Standardize one comma-separated part of an address.

    ``bare_street`` marks a first part with no house number anywhere in the
    address ("Main Street"), where the last word may be the street suffix.
    """
    words = list(words)
    keys = [_key(w) for w in words]
    count = len(words)

    # A state code right before a ZIP ("FL 33101", "CT 06103") is never a unit or a suffix.
    protected = {
        i for i in range(count - 1)
        if keys[i].upper() in _REGION_CODES and _ZIP_LIKE.match(words[i + 1].rstrip(".,;"))
    }
    numbered = _starts_with_house_number(words)
    used: set[int] = set(protected)

    # One street suffix per street line
    suffix_at = None
    if numbered:
        for i in range(2, count):
            if keys[i] in STREET_SUFFIXES and i not in protected:
                suffix_at = i
                break
    elif bare_street and count >= 2:
        last = count - 1
        is_state_code = words[last].isupper() and keys[last].upper() in _REGION_CODES
        if keys[last] in STREET_SUFFIXES and not is_state_code:
            suffix_at = last
    if suffix_at is not None:
        std = STREET_SUFFIXES[keys[suffix_at]]
        if words[suffix_at] != std:
            changes.append(f"suffix: {words[suffix_at]} -> {std}")
            words[suffix_at] = std
        used.add(suffix_at)

    # Directionals: right after the house number, or right after the suffix
    directional_at = []
    if numbered and count >= 3 and keys[1] in DIRECTIONALS and keys[2] not in STREET_SUFFIXES:
        directional_at.append(1)
    if suffix_at is not None and suffix_at + 1 < count and keys[suffix_at + 1] in DIRECTIONALS:
        after = suffix_at + 2
        if after >= count or keys[after] in UNIT_TYPES or words[after].startswith("#"):
            directional_at.append(suffix_at + 1)
    for i in directional_at:
        if i in used:
            continue
        std = DIRECTIONALS[keys[i]]
        if words[i] != std:
            changes.append(f"directional: {words[i]} -> {std}")
            words[i] = std
        used.add(i)

    # Unit words: only next to their number ("Suite 200", "3rd Floor")
    for i in range(count):
        if i in used or keys[i] == "#" or keys[i] not in UNIT_TYPES:
            continue
        followed = i + 1 < count and _is_unit_id(words[i + 1])
        preceded = i > 0 and bool(_ORDINAL.match(words[i - 1].rstrip(".,;")))
        if followed or preceded:
            std = UNIT_TYPES[keys[i]]
            if words[i] != std:
                changes.append(f"unit_type: {words[i]} -> {std}")
                words[i] = std

    return words


def standardize_address(address: str) -> dict:
    """Standardize a single address string. Commas and city names are kept."""
    original = text(address)
    if not original:
        return {"standardized": "", "changes": []}

    changes = []

    # Remove extra whitespace
    result = re.sub(r'\s+', ' ', original).strip()
    if result != original:
        changes.append("removed_extra_whitespace")

    # "P.O. Box", "P O Box" and "Post Office Box" all become "PO Box"
    po_box = _PO_BOX.sub("PO Box", result)
    if po_box != result:
        changes.append("po_box: PO Box")
        result = po_box

    parts = [part.split() for part in result.split(",")]
    parts = [words for words in parts if words]
    any_numbered = any(_starts_with_house_number(words) for words in parts)

    standardized = []
    for position, words in enumerate(parts):
        bare_street = position == 0 and not any_numbered
        standardized.append(" ".join(_standardize_words(words, bare_street, changes)))

    return {"standardized": ", ".join(standardized), "changes": changes}


def standardize_state(state: str) -> str:
    """Standardize a state/province to its abbreviation."""
    clean = text(state)
    if not clean:
        return ""

    lower = clean.lower()

    # Already abbreviated
    if len(lower) == 2:
        return lower.upper()

    # Check US states
    if lower in STATE_ABBREVS:
        return STATE_ABBREVS[lower]

    # Check Canadian provinces
    if lower in PROVINCE_ABBREVS:
        return PROVINCE_ABBREVS[lower]

    return clean


def _is_us(country) -> bool:
    return re.sub(r"[.\s]+", " ", text(country).lower()).strip() in _US_NAMES


def standardize_zip(zipcode: str, country: str | None = None) -> str:
    """Standardize a postal code.

    A code read as a number loses its ".0" ("2139.0" gives "2139"). Leading
    zeros are put back only when ``country`` names the United States: a
    4 digit code is a full postal code in many other countries, so with no
    country the digits are kept as they are. ZIP+4 and Canadian codes are
    formatted.
    """
    clean = text(zipcode)
    if not clean:
        return ""

    if re.fullmatch(r'\d+\.0', clean):
        clean = clean[:-2]

    us = _is_us(country)

    # US ZIP: 5 digits (leading zeros restored for US rows only)
    if re.fullmatch(r'\d{1,5}', clean):
        return clean.zfill(5) if us and len(clean) >= 3 else clean

    # US ZIP+4
    if re.fullmatch(r'\d{5}-\d{4}', clean):
        return clean
    if us and re.fullmatch(r'\d{8,9}', clean):
        digits = clean.zfill(9)
        return f"{digits[:5]}-{digits[5:]}"

    # Canadian postal code: A1A 1A1
    canadian = re.sub(r'\s+', '', clean).upper()
    if re.fullmatch(r'[A-Z]\d[A-Z]\d[A-Z]\d', canadian):
        return f"{canadian[:3]} {canadian[3:]}"

    return clean


_NOT_POSTAL_ADDRESS = {"email", "mail", "ip", "mac", "url", "web", "website", "site", "wallet", "http", "https"}
_NOT_POSTAL_CODE = {"file", "files", "archive", "path", "url", "download"}


def _name_words(col) -> list[str]:
    """Words of a column name: "BillingState" and "billing_state" both give billing, state."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(col))
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _column_kind(col) -> str | None:
    """Which standardizer a column needs: "address", "state", "zip" or None.

    Names are read word by word, so "email_address", "ip_address" and
    "real_estate_type" are not address or state columns.
    """
    words = _name_words(col)
    if any(w.startswith(("address", "addr", "street")) or w.endswith("address") for w in words):
        if not any(w in _NOT_POSTAL_ADDRESS or w.endswith(("emailaddress", "ipaddress")) for w in words):
            return "address"
        return None
    if any(w in ("state", "province", "states", "provinces")
           or (w.endswith(("state", "province")) and not w.endswith("estate")) for w in words):
        return "state"
    if any(w.startswith(("zip", "postal", "postcode")) or w.endswith(("zip", "zipcode", "postalcode", "postcode"))
           for w in words):
        if not any(w in _NOT_POSTAL_CODE or w.startswith("zipped") for w in words):
            return "zip"
    return None


def _us_rows(df: pd.DataFrame, kinds: dict) -> list[bool]:
    """Per row: True when the row is known to be in the United States.

    The country column decides when it is filled. Without a country, a state
    whose ZIP codes start with 0 (for example MA or NJ) also counts, since
    that is the only case where a US ZIP can have lost a leading zero.
    """
    country_cols = country_columns(df)
    state_cols = [c for c, kind in kinds.items() if kind == "state"]
    countries = df[country_cols[0]].tolist() if country_cols else [None] * len(df)
    states = df[state_cols[0]].tolist() if state_cols else [None] * len(df)

    known = []
    for country, state in zip(countries, states):
        if is_filled(country):
            known.append(_is_us(country))
        else:
            known.append(standardize_state(state) in _ZERO_ZIP_STATES)
    return known


def standardize_addresses_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize the address, state and postal code columns of a DataFrame.

    Blank cells stay blank and are not counted as changes. Postal codes get
    leading zeros back only on rows known to be in the United States.
    """
    df = df.copy()
    stats = {"columns_processed": [], "total_changes": 0}

    kinds = {col: _column_kind(col) for col in df.columns}
    kinds = {col: kind for col, kind in kinds.items() if kind}
    us_rows = _us_rows(df, kinds) if "zip" in kinds.values() else []

    for col, kind in kinds.items():
        old_values = df[col].tolist()

        if kind == "address":
            new_values = []
            changes = 0
            for value in old_values:
                if not is_filled(value):
                    new_values.append(value)
                    continue
                result = standardize_address(value)
                new_values.append(result["standardized"])
                changes += len(result["changes"])
        elif kind == "state":
            new_values = [standardize_state(v) if is_filled(v) else v for v in old_values]
            changes = sum(1 for old, new in zip(old_values, new_values) if text(old) != text(new))
        else:
            new_values = [
                standardize_zip(v, "US" if us else None) if is_filled(v) else v
                for v, us in zip(old_values, us_rows)
            ]
            changes = sum(1 for old, new in zip(old_values, new_values) if text(old) != text(new))

        df[col] = pd.Series(new_values, index=df.index, dtype=object).infer_objects()
        stats["columns_processed"].append(col)
        stats["total_changes"] += int(changes)

    stats["records_processed"] = len(df)
    return df, stats
