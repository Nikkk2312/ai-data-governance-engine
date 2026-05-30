"""Generate a realistic 200-record messy lead dataset for demo purposes."""

import random
import string
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

random.seed(42)

FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda",
    "David", "Elizabeth", "William", "Barbara", "Richard", "Susan", "Joseph", "Jessica",
    "Thomas", "Sarah", "Charles", "Karen", "Christopher", "Lisa", "Daniel", "Nancy",
    "Matthew", "Betty", "Anthony", "Margaret", "Mark", "Sandra", "Steven", "Ashley",
    "Paul", "Emily", "Andrew", "Donna", "Joshua", "Michelle", "Kenneth", "Carol",
    "Kevin", "Amanda", "Brian", "Dorothy", "George", "Melissa", "Timothy", "Deborah",
    "Jason", "Stephanie", "Ryan", "Rebecca", "Jacob", "Sharon", "Eric", "Anna",
    "Nicholas", "Angela", "Jonathan", "Emma", "Scott", "Nicole", "Brandon", "Helen",
    "Benjamin", "Samantha", "Alexander", "Katherine", "Patrick", "Christine",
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
    "Kelly", "Howard", "Kim", "Cox", "Ward", "Richardson", "Watson", "Brooks",
    "Wood", "Bennett", "Gray", "Hughes", "Price", "Patel", "Myers", "Long",
]

COMPANIES = [
    ("Acme Corp", "acmecorp.com", "Enterprise Software"),
    ("Globex International", "globex.io", "SaaS"),
    ("Initech Solutions", "initech.com", "Technology"),
    ("TechStart", "techstart.co", "Fintech"),
    ("DataFlow AI", "dataflow.ai", "AI/ML"),
    ("CloudNine Systems", "cloudnine.io", "Cloud Infrastructure"),
    ("RevOps Hub", "revopshub.com", "MarTech"),
    ("SignalFire Analytics", "signalfire.co", "Analytics"),
    ("PipelinePro", "pipelinepro.io", "Sales Tech"),
    ("GrowthEngine", "growthengine.com", "Marketing"),
    ("Nexus Partners", "nexuspartners.co", "Consulting"),
    ("Quantum Labs", "quantumlabs.ai", "AI/ML"),
    ("Velocity Software", "velocitysw.com", "Enterprise Software"),
    ("BrightPath", "brightpath.io", "EdTech"),
    ("FinServ Global", "finservglobal.com", "Financial Services"),
    ("MedTech Solutions", "medtechsol.com", "Healthcare"),
    ("CyberShield", "cybershield.io", "Cybersecurity"),
    ("EcoTrack", "ecotrack.co", "CleanTech"),
    ("PropTech Innovations", "proptechinno.com", "Real Estate Tech"),
    ("LogiFlow", "logiflow.io", "Logistics"),
    ("Apex Digital", "apexdigital.com", "Agency"),
    ("NovaPay", "novapay.io", "Fintech"),
    ("Stratify", "stratify.co", "Consulting"),
    ("Clearbit", "clearbit.com", "Data"),
    ("HubSpot", "hubspot.com", "MarTech"),
    ("Salesforce", "salesforce.com", "CRM"),
    ("Stripe", "stripe.com", "Payments"),
    ("Figma", "figma.com", "Design"),
    ("Notion Labs", "notion.so", "Productivity"),
    ("Vercel", "vercel.com", "Developer Tools"),
]

TITLES = [
    "CEO", "CTO", "CFO", "CMO", "VP of Sales", "VP of Marketing",
    "VP of Engineering", "Director of Sales", "Director of Marketing",
    "Director of Operations", "Head of Growth", "Head of Product",
    "Senior Account Executive", "Senior Software Engineer", "Sales Manager",
    "Marketing Manager", "Product Manager", "Account Executive", "SDR", "BDR",
    "Marketing Coordinator", "Data Analyst", "RevOps Specialist",
    "Customer Success Manager", "Solutions Architect", "Growth Lead",
    "Demand Gen Manager", "Content Strategist", "DevOps Engineer",
]

CITIES = ["San Francisco", "New York", "Austin", "Boston", "Chicago", "Seattle",
           "Denver", "Los Angeles", "London", "Toronto", "Berlin", "Singapore"]
COUNTRIES = ["US", "US", "US", "US", "US", "US", "US", "US", "UK", "CA", "DE", "SG"]

SUFFIXES = ["", "", "", "", " Inc.", " LLC", " Ltd.", ", Inc."]


def generate():
    now = datetime(2026, 5, 30)
    rows = []

    for i in range(200):
        fn = random.choice(FIRST_NAMES)
        ln = random.choice(LAST_NAMES)
        company = random.choice(COMPANIES)
        title = random.choice(TITLES) if random.random() > 0.15 else ""
        city_idx = random.randint(0, len(CITIES) - 1)

        # Email formats
        email_formats = [
            f"{fn.lower()}.{ln.lower()}@{company[1]}",
            f"{fn.lower()[0]}{ln.lower()}@{company[1]}",
            f"{fn.lower()}@{company[1]}",
        ]
        email = random.choice(email_formats)

        # Introduce messiness
        mess = random.random()
        if mess < 0.05:
            fn = fn.upper()
        elif mess < 0.10:
            fn = fn.lower()
            ln = ln.lower()

        # Phone (35% missing)
        phone = f"+1-555-{random.randint(1000, 9999)}" if random.random() > 0.35 else ""

        # Website with varying formats
        website_fmts = [company[1], f"https://www.{company[1]}", f"http://{company[1]}/about", f"www.{company[1]}?utm_source=google"]
        website = random.choice(website_fmts) if random.random() > 0.1 else ""

        # Some duplicates (~8%)
        if i > 10 and random.random() < 0.08:
            prev = rows[random.randint(max(0, i - 20), i - 1)]
            fn = prev["first_name"].upper() if random.random() > 0.5 else prev["first_name"].lower()
            ln = prev["last_name"]
            email = prev["email"].upper() if random.random() > 0.5 else prev["email"]
            company = (prev["company"].replace(" Inc.", "").replace(" LLC", ""), prev.get("website", "").replace("https://www.", "").replace("http://", "").split("/")[0].split("?")[0], prev.get("industry", ""))

        # Role-based / disposable emails (~5%)
        if random.random() < 0.03:
            email = f"info@{company[1]}"
        elif random.random() < 0.03:
            email = f"{fn.lower()}@mailinator.com"
        elif random.random() < 0.02:
            email = ""

        # Company suffix noise
        company_name = company[0] + random.choice(SUFFIXES)

        # Date spread
        days_ago = random.choices(
            [random.randint(1, 30), random.randint(31, 90), random.randint(91, 200), random.randint(201, 700)],
            weights=[40, 25, 20, 15],
        )[0]
        last_mod = (now - timedelta(days=days_ago)).strftime("%Y-%m-%d")

        rows.append({
            "first_name": fn,
            "last_name": ln,
            "email": email,
            "company": company_name,
            "website": website,
            "phone": phone,
            "title": title,
            "industry": company[2] if random.random() > 0.2 else "",
            "city": CITIES[city_idx] if random.random() > 0.1 else "",
            "country": COUNTRIES[city_idx] if random.random() > 0.05 else "",
            "last_modified": last_mod,
        })

    df = pd.DataFrame(rows)
    output = Path(__file__).parent.parent / "data" / "sample_leads.csv"
    df.to_csv(output, index=False)
    print(f"Generated {len(df)} records -> {output}")
    print(f"  Missing emails: {df['email'].eq('').sum()}")
    print(f"  Missing titles: {df['title'].eq('').sum()}")
    print(f"  Missing phones: {df['phone'].eq('').sum()}")
    print(f"  Duplicate-ish names: ~{int(len(df) * 0.08)}")


if __name__ == "__main__":
    generate()
