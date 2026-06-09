"""Gender detection from first name — using statistical name frequency data."""

from __future__ import annotations

import pandas as pd


# Common first names with gender associations (top names by frequency)
# This is a simplified approach — production would use a full name database
MALE_NAMES = {
    "james", "john", "robert", "michael", "david", "william", "richard", "joseph",
    "thomas", "charles", "christopher", "daniel", "matthew", "anthony", "mark",
    "donald", "steven", "paul", "andrew", "joshua", "kenneth", "kevin", "brian",
    "george", "timothy", "ronald", "edward", "jason", "jeffrey", "ryan",
    "jacob", "gary", "nicholas", "eric", "jonathan", "stephen", "larry", "justin",
    "scott", "brandon", "benjamin", "samuel", "raymond", "gregory", "frank",
    "alexander", "patrick", "jack", "dennis", "jerry", "tyler", "aaron",
    "nathan", "henry", "peter", "adam", "douglas", "zachary", "walter",
    "kyle", "harold", "carl", "jeremy", "gerald", "keith", "roger", "arthur",
    "terry", "sean", "austin", "noah", "lawrence", "jesse", "joe", "bryan",
    "billy", "jordan", "albert", "dylan", "bruce", "gabriel", "ralph", "roy",
    "eugene", "russell", "bobby", "mason", "philip", "louis", "harry", "vincent",
    "ethan", "liam", "aiden", "logan", "owen", "lucas", "connor", "elijah",
    "muhammad", "ali", "ahmed", "omar", "raj", "amit", "vikram", "chen",
    "wei", "hiroshi", "takeshi", "carlos", "juan", "pedro", "miguel", "jose",
    "andreas", "stefan", "hans", "lars", "erik", "jan", "pieter", "marc",
}

FEMALE_NAMES = {
    "mary", "patricia", "jennifer", "linda", "barbara", "elizabeth", "susan",
    "jessica", "sarah", "karen", "lisa", "nancy", "betty", "margaret", "sandra",
    "ashley", "dorothy", "kimberly", "emily", "donna", "michelle", "carol",
    "amanda", "melissa", "deborah", "stephanie", "rebecca", "sharon", "laura",
    "cynthia", "kathleen", "amy", "angela", "shirley", "anna", "brenda",
    "pamela", "emma", "nicole", "helen", "samantha", "katherine", "christine",
    "debra", "rachel", "carolyn", "janet", "catherine", "maria", "heather",
    "diane", "ruth", "julie", "olivia", "joyce", "virginia", "victoria",
    "kelly", "lauren", "christina", "joan", "evelyn", "judith", "megan",
    "andrea", "cheryl", "hannah", "jacqueline", "martha", "gloria", "teresa",
    "ann", "sara", "madison", "frances", "kathryn", "janice", "jean",
    "abigail", "alice", "julia", "judy", "sophia", "grace", "denise",
    "amber", "doris", "marilyn", "danielle", "beverly", "isabella", "theresa",
    "diana", "natalie", "brittany", "charlotte", "marie", "kayla", "alexis",
    "lori", "fatima", "aisha", "priya", "anita", "mei", "yuki", "sakura",
    "elena", "sofia", "lucia", "carmen", "anna", "marie", "ingrid", "astrid",
}

# Gender-ambiguous names
NEUTRAL_NAMES = {
    "alex", "taylor", "jordan", "casey", "riley", "avery", "morgan",
    "quinn", "charlie", "drew", "dakota", "reese", "sage", "skyler",
    "blake", "cameron", "logan", "parker", "robin", "sam", "pat",
    "jamie", "jesse", "tracy", "chris", "lee", "terry", "kim",
}


def detect_gender(first_name: str | None) -> dict:
    """Detect likely gender from first name.

    Returns: {"gender": "male"|"female"|"unknown", "confidence": float}
    """
    if not first_name or not isinstance(first_name, str):
        return {"gender": "unknown", "confidence": 0.0}

    name = first_name.strip().lower().split()[0] if first_name.strip() else ""

    if not name:
        return {"gender": "unknown", "confidence": 0.0}

    if name in NEUTRAL_NAMES:
        return {"gender": "neutral", "confidence": 0.5}

    if name in MALE_NAMES:
        return {"gender": "male", "confidence": 0.85}

    if name in FEMALE_NAMES:
        return {"gender": "female", "confidence": 0.85}

    # Heuristic: names ending in 'a' are more likely female in many cultures
    if name.endswith("a") and not name.endswith("sha") and len(name) > 3:
        return {"gender": "female", "confidence": 0.6}

    # Names ending in common male suffixes
    if name.endswith(("son", "ton", "den", "don")):
        return {"gender": "male", "confidence": 0.6}

    return {"gender": "unknown", "confidence": 0.0}


def add_gender_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add gender detection column based on first name."""
    df = df.copy()
    first_col = None
    for col in df.columns:
        if col.lower() in ("first_name", "firstname", "given_name"):
            first_col = col
            break

    if not first_col:
        return df

    genders = df[first_col].apply(detect_gender)
    df["gender_detected"] = genders.apply(lambda x: x["gender"])
    df["gender_confidence"] = genders.apply(lambda x: x["confidence"])

    return df
