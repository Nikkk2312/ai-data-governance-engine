"""Gender guess from a first name, using a short built-in name list.

This is a lookup in three small hand-written sets of first names. It is not a
statistical model and it holds no name frequency data. A name outside the sets
comes back as "unknown". The result is a guess from a name, not a fact about a
person, and it is wrong for many names that are used for more than one gender.
"""

from __future__ import annotations

import pandas as pd


# Common first names with a usual gender association. A short list, not a full name database.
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

# Fixed values, not measured accuracy: a list hit, a neutral name, a last-letter guess.
LIST_CONFIDENCE = 0.85
NEUTRAL_CONFIDENCE = 0.5
SUFFIX_CONFIDENCE = 0.55

_FIRST_NAME_COLUMNS = ("first_name", "firstname", "given_name")
_OUTPUT_COLUMNS = ("gender_detected", "gender_confidence")


def _unknown() -> dict:
    return {"gender": "unknown", "confidence": 0.0, "method": "none"}


def detect_gender(first_name: str | None, guess_from_suffix: bool = False) -> dict:
    """Guess a likely gender from a first name.

    Returns: {"gender": "male"|"female"|"neutral"|"unknown", "confidence": float, "method": str}

    Only names in the built-in lists get an answer ("method": "name_list").
    With ``guess_from_suffix=True`` a name outside the lists is guessed from
    its ending ("method": "suffix_guess"). That guess is off by default: names
    such as Mustafa, Luca and Akira end in "a" and are usually male.
    """
    if not isinstance(first_name, str) or not first_name.strip():
        return _unknown()

    name = first_name.strip().lower().split()[0]

    if name in NEUTRAL_NAMES:
        return {"gender": "neutral", "confidence": NEUTRAL_CONFIDENCE, "method": "name_list"}

    if name in MALE_NAMES:
        return {"gender": "male", "confidence": LIST_CONFIDENCE, "method": "name_list"}

    if name in FEMALE_NAMES:
        return {"gender": "female", "confidence": LIST_CONFIDENCE, "method": "name_list"}

    if guess_from_suffix:
        if name.endswith("a") and not name.endswith("sha") and len(name) > 3:
            return {"gender": "female", "confidence": SUFFIX_CONFIDENCE, "method": "suffix_guess"}
        if name.endswith(("son", "ton", "den", "don")):
            return {"gender": "male", "confidence": SUFFIX_CONFIDENCE, "method": "suffix_guess"}

    return _unknown()


def add_gender_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add a gender guess column based on the first-name column, when there is one."""
    df = df.copy()
    first_col = None
    for col in df.columns:
        if col in _OUTPUT_COLUMNS or isinstance(df[col], pd.DataFrame):
            continue
        if str(col).strip().lower().replace(" ", "_") in _FIRST_NAME_COLUMNS:
            first_col = col
            break

    if first_col is None:
        return df

    guesses = [detect_gender(value) for value in df[first_col].tolist()]
    df["gender_detected"] = pd.Series([g["gender"] for g in guesses], index=df.index, dtype=object)
    df["gender_confidence"] = pd.Series([g["confidence"] for g in guesses], index=df.index, dtype=float)

    return df
