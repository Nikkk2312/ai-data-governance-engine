"""Built-in sample dataset: a messy, made-up contact list.

Every person, company, domain and phone number here is fictional:
- company domains use the reserved ``.example`` ending (RFC 2606), so they never resolve
- US and Canadian phone numbers use the 555-01xx block set aside for fiction
- UK numbers use the Ofcom drama range 020 7946 0xxx
- German numbers use the Bundesnetzagentur drama range 030 23125 xxx

The list is messy on purpose so each pipeline stage has something to do:
duplicates (same email in a different case, plus-tags, name typos), missing
fields, job titles written many ways, mixed country names, mixed phone
formats, role-based and throwaway email addresses, and stale records.
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

SAMPLE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "sample_leads.csv"
SAMPLE_SIZE = 200
SAMPLE_SEED = 42
# The date the bundled CSV is written "as of", so regenerating it gives the same file every
# time. Dates are shifted to today when the sample is loaded (see rebase_dates).
SAMPLE_AS_OF = date(2026, 12, 1)
DATE_COLUMN = "last_modified"

FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda",
    "David", "Elizabeth", "William", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
    "Thomas", "Sarah", "Charles", "Karen", "Daniel", "Lisa", "Matthew", "Nancy",
    "Anthony", "Margaret", "Mark", "Sandra", "Steven", "Ashley", "Paul", "Emily",
    "Andrew", "Donna", "Joshua", "Michelle", "Kenneth", "Carol", "Kevin", "Amanda",
    "Brian", "Melissa", "George", "Deborah", "Jason", "Stephanie", "Ryan", "Rebecca",
    "Jacob", "Sharon", "Eric", "Anna", "Nicholas", "Angela", "Jonathan", "Emma",
    "Scott", "Nicole", "Benjamin", "Samantha", "Alexander", "Katherine", "Priya", "Arjun",
    "Mei", "Kenji", "Fatima", "Omar", "Sofia", "Mateo",
]

LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson", "Anderson", "Thomas",
    "Taylor", "Moore", "Jackson", "Martin", "Lee", "Thompson", "White", "Harris",
    "Clark", "Lewis", "Robinson", "Walker", "Young", "Allen", "King", "Wright",
    "Scott", "Torres", "Nguyen", "Hill", "Green", "Adams", "Nelson", "Baker",
    "Hall", "Rivera", "Campbell", "Mitchell", "Carter", "Roberts", "Phillips",
    "Evans", "Turner", "Parker", "Edwards", "Collins", "Stewart", "Morris",
    "Murphy", "Cook", "Rogers", "Morgan", "Cooper", "Peterson", "Bailey", "Reed",
    "Kelly", "Howard", "Kim", "Cox", "Ward", "Patel", "Sharma", "Tanaka", "Okafor",
]

# (name, domain, industry, typical headcount). All made up.
COMPANIES = [
    ("Northwind Analytics", "northwind-analytics.example", "Analytics", 320),
    ("Bluepeak Systems", "bluepeak-systems.example", "Enterprise Software", 4500),
    ("Lakeside Robotics", "lakeside-robotics.example", "Manufacturing", 850),
    ("Harbor and Vine Foods", "harborvine-foods.example", "Food and Beverage", 140),
    ("Copperleaf Health", "copperleaf-health.example", "Healthcare", 2100),
    ("Tallgrass Logistics", "tallgrass-logistics.example", "Logistics", 610),
    ("Quietbrook Software", "quietbrook.example", "SaaS", 75),
    ("Ironbridge Capital", "ironbridge-capital.example", "Financial Services", 260),
    ("Sunfield Energy", "sunfield-energy.example", "CleanTech", 430),
    ("Maplewood Learning", "maplewood-learning.example", "EdTech", 95),
    ("Driftwood Media", "driftwood-media.example", "Media", 55),
    ("Stonegate Security", "stonegate-security.example", "Cybersecurity", 180),
    ("Brightwater Payments", "brightwater-pay.example", "Fintech", 390),
    ("Fernhill Retail Group", "fernhill-retail.example", "Retail", 5200),
    ("Redcedar Cloud", "redcedar-cloud.example", "Cloud Infrastructure", 240),
    ("Palisade Insurance", "palisade-insurance.example", "Insurance", 1300),
    ("Wrenfield Marketing", "wrenfield.example", "Marketing", 42),
    ("Kestrel Aerospace", "kestrel-aero.example", "Aerospace", 2900),
    ("Oakhaven Property", "oakhaven-property.example", "Real Estate", 120),
    ("Silverbirch Consulting", "silverbirch.example", "Consulting", 68),
    ("Meridian Biolabs", "meridian-biolabs.example", "Biotech", 510),
    ("Highmoor Telecom", "highmoor-telecom.example", "Telecommunications", 3700),
    ("Larkspur Design Studio", "larkspur-design.example", "Design", 28),
    ("Granite Peak Hardware", "granitepeak.example", "Hardware", 760),
]

# The same job written the way real lists write it: several ways.
TITLE_VARIANTS = [
    ["VP Sales", "VP of Sales", "Vice President, Sales", "vp sales", "V.P. Sales", "Vice President of Sales"],
    ["VP Marketing", "Vice President of Marketing", "VP, Marketing", "vp marketing"],
    ["Sr. Mgr Marketing", "Senior Marketing Manager", "Sr Marketing Manager", "MARKETING MANAGER (SR)"],
    ["Dir. of Engineering", "Director of Engineering", "Engineering Director", "Dir Engineering"],
    ["Director of Sales", "Sales Director", "Dir. Sales", "DIRECTOR OF SALES"],
    ["CEO", "Chief Executive Officer", "Founder & CEO", "ceo"],
    ["CTO", "Chief Technology Officer", "Co-Founder and CTO"],
    ["CFO", "Chief Financial Officer"],
    ["CMO", "Chief Marketing Officer"],
    ["Head of Growth", "Growth Lead", "Head, Growth"],
    ["Account Executive", "AE", "Sr. Account Executive", "Senior Account Executive"],
    ["SDR", "Sales Development Rep", "Sales Development Representative"],
    ["Product Manager", "Sr. Product Manager", "Product Mgr"],
    ["Software Engineer", "Sr. Software Engineer", "Senior Software Eng.", "Software Developer"],
    ["Data Analyst", "Sr. Data Analyst", "Analyst, Data"],
    ["RevOps Manager", "Revenue Operations Manager", "Mgr, Revenue Operations"],
    ["Customer Success Manager", "CSM", "Customer Success Mgr"],
    ["Marketing Coordinator", "Marketing Coord.", "Asst. Marketing Manager"],
    ["Operations Manager", "Ops Manager", "Mgr Operations"],
    ["HR Manager", "Human Resources Manager", "People Operations Manager"],
]

# (city, state or region, country code, country spellings seen in the wild, phone maker)
LOCATIONS = [
    ("San Francisco", "California", ["US", "USA", "United States", "U.S."], "us", "415"),
    ("Los Angeles", "California", ["US", "USA", "United States"], "us", "213"),
    ("New York", "New York", ["US", "USA", "United States", "us"], "us", "212"),
    ("Austin", "Texas", ["US", "United States", "USA"], "us", "512"),
    ("Chicago", "Illinois", ["US", "USA", "United States of America"], "us", "312"),
    ("Boston", "Massachusetts", ["US", "USA"], "us", "617"),
    ("Seattle", "Washington", ["US", "United States"], "us", "206"),
    ("Denver", "Colorado", ["US", "USA"], "us", "303"),
    ("Toronto", "Ontario", ["CA", "Canada"], "us", "416"),
    ("London", "England", ["UK", "United Kingdom", "GB", "Great Britain"], "uk", None),
    ("Berlin", "Berlin", ["DE", "Germany", "Deutschland"], "de", None),
]

COMPANY_SUFFIXES = ["", "", "", "", " Inc.", " LLC", " Ltd.", ", Inc.", " Corp"]
THROWAWAY_DOMAIN = "mailinator.com"
ROLE_PREFIXES = ["info", "sales", "contact", "support"]


def _phone(rng: random.Random, kind: str, area: str | None) -> str:
    """Return a fictional phone number in one of several real-world formats."""
    last = rng.randint(100, 199)  # 555-0100 to 555-0199 is reserved for fiction
    if kind == "us":
        formats = [
            f"+1 {area} 555 0{last}",
            f"({area}) 555-0{last}",
            f"{area}-555-0{last}",
            f"{area}555" + f"0{last}",
            f"+1-{area}-555-0{last}",
            f"{area}.555.0{last}",
        ]
        return rng.choice(formats)
    if kind == "uk":
        tail = rng.randint(0, 999)
        return rng.choice([f"+44 20 7946 0{tail:03d}", f"020 7946 0{tail:03d}", f"+442079460{tail:03d}"])
    tail = rng.randint(0, 999)
    return rng.choice([f"+49 30 23125 {tail:03d}", f"030 23125{tail:03d}", f"+493023125{tail:03d}"])


def _website(rng: random.Random, domain: str) -> str:
    return rng.choice([
        domain,
        f"https://www.{domain}",
        f"http://{domain}/about",
        f"www.{domain}?utm_source=newsletter",
        f"https://{domain}/",
        f"HTTPS://WWW.{domain.upper()}",
    ])


def _email(rng: random.Random, first: str, last: str, domain: str) -> str:
    f, l = first.lower(), last.lower()
    return rng.choice([f"{f}.{l}@{domain}", f"{f[0]}{l}@{domain}", f"{f}@{domain}", f"{f}_{l}@{domain}"])


def generate_sample(n: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED, as_of: date | None = None) -> pd.DataFrame:
    """Generate the sample list. Same seed and date give the same rows."""
    rng = random.Random(seed)
    as_of = as_of or date.today()
    rows: list[dict] = []

    while len(rows) < n:
        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        name, domain, industry, headcount = rng.choice(COMPANIES)
        city, state, countries, phone_kind, area = rng.choice(LOCATIONS)
        title = rng.choice(rng.choice(TITLE_VARIANTS)) if rng.random() > 0.12 else ""
        email = _email(rng, first, last, domain)

        # Casing noise in names
        roll = rng.random()
        if roll < 0.06:
            first, last = first.upper(), last.upper()
        elif roll < 0.12:
            first, last = first.lower(), last.lower()

        # Email problems
        roll = rng.random()
        if roll < 0.03:
            email = f"{rng.choice(ROLE_PREFIXES)}@{domain}"
        elif roll < 0.06:
            email = f"{first.lower()}{rng.randint(10, 99)}@{THROWAWAY_DOMAIN}"
        elif roll < 0.08:
            email = rng.choice([f"{first.lower()}.{last.lower()}@", f"{first.lower()} at {domain}", "n/a"])
        elif roll < 0.11:
            email = ""
        elif roll < 0.16:
            email = email.upper()
        elif roll < 0.19:
            email = f"  {email} "

        days_ago = rng.choices(
            [rng.randint(1, 30), rng.randint(31, 90), rng.randint(91, 200), rng.randint(201, 700)],
            weights=[40, 25, 20, 15],
        )[0]

        row = {
            "first_name": first,
            "last_name": last,
            "email": email,
            "company": name + rng.choice(COMPANY_SUFFIXES),
            "website": _website(rng, domain) if rng.random() > 0.12 else "",
            "phone": _phone(rng, phone_kind, area) if rng.random() > 0.3 else "",
            "title": title,
            "industry": industry if rng.random() > 0.2 else "",
            "city": city if rng.random() > 0.1 else "",
            "country": rng.choice(countries) if rng.random() > 0.06 else "",
            "last_modified": (as_of - timedelta(days=days_ago)).isoformat() if rng.random() > 0.03 else "",
            "state": state if rng.random() > 0.15 else "",
            "employees": max(5, int(headcount * rng.uniform(0.85, 1.15))) if rng.random() > 0.25 else "",
        }
        rows.append(row)

        # Duplicates of the row just added (about 1 in 9 rows gets one)
        if len(rows) < n and row["email"] and "@" in row["email"] and rng.random() < 0.11:
            dup = dict(row)
            kind = rng.choice(["case", "plus_tag", "typo", "sparse"])
            clean_email = row["email"].strip()
            if kind == "case":
                dup["email"] = clean_email.upper() if clean_email != clean_email.upper() else clean_email.lower()
                dup["first_name"] = row["first_name"].upper()
            elif kind == "plus_tag":
                local, _, dom = clean_email.partition("@")
                dup["email"] = f"{local}+{rng.choice(['news', 'webinar', 'trial'])}@{dom}"
                dup["title"] = ""
            elif kind == "typo":
                # Same person entered twice with a typo in the name and another email format
                fn = row["first_name"]
                dup["first_name"] = fn + fn[-1] if len(fn) > 3 else fn
                local, _, dom = clean_email.partition("@")
                dup["email"] = f"{row['first_name'].lower()[0]}.{row['last_name'].lower()}@{dom}"
            else:
                # Same email, but this copy holds the fields the first one is missing
                dup["phone"] = dup["phone"] or _phone(rng, phone_kind, area)
                dup["title"] = dup["title"] or rng.choice(rng.choice(TITLE_VARIANTS))
                dup["industry"] = ""
                dup["city"] = ""
            dup["company"] = name + rng.choice(COMPANY_SUFFIXES)
            dup["last_modified"] = (as_of - timedelta(days=rng.randint(1, 400))).isoformat()
            rows.append(dup)

    df = pd.DataFrame(rows[:n])
    return df.replace("", pd.NA)


def rebase_dates(df: pd.DataFrame, column: str = DATE_COLUMN, as_of: date | None = None) -> pd.DataFrame:
    """Shift every date in ``column`` so the newest one is yesterday.

    The bundled CSV has fixed dates. Without this shift the whole sample would
    drift into "stale" as the calendar moves on, and the freshness checks would
    have nothing to show.
    """
    if column not in df.columns:
        return df
    df = df.copy()
    parsed = pd.to_datetime(df[column], errors="coerce")
    if parsed.notna().sum() == 0:
        return df
    as_of = as_of or date.today()
    target = datetime.combine(as_of, datetime.min.time()) - timedelta(days=1)
    shift = target - parsed.max().to_pydatetime().replace(tzinfo=None)
    shifted = (parsed + shift).dt.strftime("%Y-%m-%d")
    df[column] = shifted.where(parsed.notna(), df[column])
    return df


def is_bundled_sample(path: str | Path) -> bool:
    """True when ``path`` points at the sample CSV that ships with the repo."""
    try:
        return Path(path).resolve() == SAMPLE_PATH.resolve()
    except OSError:
        return False


def load_sample(as_of: date | None = None) -> pd.DataFrame:
    """Load the bundled sample with dates shifted to today.

    Falls back to generating the same list in memory when the CSV is not on
    disk (for example when the package was installed without the repo).
    """
    if SAMPLE_PATH.exists():
        from engine.ingest import load_file
        df = load_file(SAMPLE_PATH)
    else:
        df = generate_sample(as_of=as_of)
    return rebase_dates(df, as_of=as_of)


def write_sample(path: str | Path = SAMPLE_PATH, as_of: date | None = None) -> Path:
    """Write a fresh copy of the sample CSV and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_sample(as_of=as_of).to_csv(path, index=False)
    return path
