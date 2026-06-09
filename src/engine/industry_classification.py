"""SIC/NAICS industry code classification from company data."""

from __future__ import annotations

import re

import pandas as pd


# SIC code mappings (top-level)
SIC_CODES = {
    "0100-0999": {"division": "A", "name": "Agriculture, Forestry, Fishing"},
    "1000-1499": {"division": "B", "name": "Mining"},
    "1500-1799": {"division": "C", "name": "Construction"},
    "2000-3999": {"division": "D", "name": "Manufacturing"},
    "4000-4999": {"division": "E", "name": "Transportation & Public Utilities"},
    "5000-5199": {"division": "F", "name": "Wholesale Trade"},
    "5200-5999": {"division": "G", "name": "Retail Trade"},
    "6000-6799": {"division": "H", "name": "Finance, Insurance, Real Estate"},
    "7000-8999": {"division": "I", "name": "Services"},
    "9100-9999": {"division": "J", "name": "Public Administration"},
}

# NAICS code mappings (2-digit sector)
NAICS_SECTORS = {
    "11": "Agriculture, Forestry, Fishing and Hunting",
    "21": "Mining, Quarrying, and Oil and Gas Extraction",
    "22": "Utilities",
    "23": "Construction",
    "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing",
    "42": "Wholesale Trade",
    "44": "Retail Trade", "45": "Retail Trade",
    "48": "Transportation and Warehousing", "49": "Transportation and Warehousing",
    "51": "Information",
    "52": "Finance and Insurance",
    "53": "Real Estate and Rental and Leasing",
    "54": "Professional, Scientific, and Technical Services",
    "55": "Management of Companies and Enterprises",
    "56": "Administrative and Support and Waste Management",
    "61": "Educational Services",
    "62": "Health Care and Social Assistance",
    "71": "Arts, Entertainment, and Recreation",
    "72": "Accommodation and Food Services",
    "81": "Other Services (except Public Administration)",
    "92": "Public Administration",
}

# Industry keyword to NAICS/SIC mapping
INDUSTRY_KEYWORDS = {
    "software": {"naics": "5112", "sic": "7372", "name": "Software Publishers"},
    "saas": {"naics": "5112", "sic": "7372", "name": "Software as a Service"},
    "cloud": {"naics": "5182", "sic": "7374", "name": "Cloud Computing"},
    "fintech": {"naics": "5222", "sic": "6159", "name": "Financial Technology"},
    "healthcare": {"naics": "6211", "sic": "8011", "name": "Healthcare Services"},
    "biotech": {"naics": "5417", "sic": "2836", "name": "Biotechnology"},
    "manufacturing": {"naics": "3399", "sic": "3999", "name": "Manufacturing"},
    "retail": {"naics": "4529", "sic": "5999", "name": "Retail"},
    "ecommerce": {"naics": "4541", "sic": "5961", "name": "Electronic Commerce"},
    "e-commerce": {"naics": "4541", "sic": "5961", "name": "Electronic Commerce"},
    "education": {"naics": "6111", "sic": "8211", "name": "Education"},
    "edtech": {"naics": "6111", "sic": "8243", "name": "Educational Technology"},
    "real estate": {"naics": "5312", "sic": "6512", "name": "Real Estate"},
    "proptech": {"naics": "5312", "sic": "6512", "name": "Property Technology"},
    "insurance": {"naics": "5241", "sic": "6311", "name": "Insurance"},
    "insurtech": {"naics": "5241", "sic": "6311", "name": "Insurance Technology"},
    "logistics": {"naics": "4931", "sic": "4731", "name": "Logistics"},
    "media": {"naics": "5121", "sic": "7812", "name": "Media & Entertainment"},
    "advertising": {"naics": "5418", "sic": "7311", "name": "Advertising"},
    "marketing": {"naics": "5418", "sic": "7311", "name": "Marketing Services"},
    "consulting": {"naics": "5416", "sic": "7389", "name": "Management Consulting"},
    "legal": {"naics": "5411", "sic": "8111", "name": "Legal Services"},
    "accounting": {"naics": "5412", "sic": "8721", "name": "Accounting Services"},
    "construction": {"naics": "2362", "sic": "1542", "name": "Construction"},
    "energy": {"naics": "2211", "sic": "4911", "name": "Energy"},
    "cleantech": {"naics": "2211", "sic": "4911", "name": "Clean Technology"},
    "telecom": {"naics": "5173", "sic": "4813", "name": "Telecommunications"},
    "cybersecurity": {"naics": "5415", "sic": "7382", "name": "Cybersecurity"},
    "security": {"naics": "5415", "sic": "7382", "name": "Security Services"},
    "food": {"naics": "3111", "sic": "2099", "name": "Food Products"},
    "restaurant": {"naics": "7225", "sic": "5812", "name": "Food Services"},
    "automotive": {"naics": "3361", "sic": "3711", "name": "Automotive"},
    "aerospace": {"naics": "3364", "sic": "3721", "name": "Aerospace"},
    "pharma": {"naics": "3254", "sic": "2834", "name": "Pharmaceuticals"},
    "hospitality": {"naics": "7211", "sic": "7011", "name": "Hospitality"},
    "gaming": {"naics": "5112", "sic": "7993", "name": "Gaming"},
    "ai": {"naics": "5415", "sic": "7372", "name": "Artificial Intelligence"},
    "machine learning": {"naics": "5415", "sic": "7372", "name": "Machine Learning"},
    "data": {"naics": "5182", "sic": "7374", "name": "Data Services"},
    "analytics": {"naics": "5182", "sic": "7374", "name": "Data Analytics"},
    "iot": {"naics": "3342", "sic": "3679", "name": "Internet of Things"},
    "hardware": {"naics": "3341", "sic": "3571", "name": "Computer Hardware"},
    "semiconductor": {"naics": "3344", "sic": "3674", "name": "Semiconductors"},
    "bank": {"naics": "5221", "sic": "6022", "name": "Banking"},
    "nonprofit": {"naics": "8131", "sic": "8641", "name": "Nonprofit"},
    "government": {"naics": "9211", "sic": "9111", "name": "Government"},
}


def classify_industry(text: str) -> dict:
    """Classify industry from free-text description."""
    if not text:
        return {"naics": "", "sic": "", "name": "Unknown", "confidence": 0.0}

    lower = text.lower().strip()

    # Direct keyword match
    for keyword, codes in INDUSTRY_KEYWORDS.items():
        if keyword in lower:
            return {**codes, "confidence": 0.85, "matched_keyword": keyword}

    # Partial match
    for keyword, codes in INDUSTRY_KEYWORDS.items():
        words = keyword.split()
        if any(w in lower.split() for w in words):
            return {**codes, "confidence": 0.6, "matched_keyword": keyword}

    return {"naics": "", "sic": "", "name": lower.title(), "confidence": 0.3}


def classify_industries_in_df(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add SIC/NAICS codes to a DataFrame based on industry column."""
    df = df.copy()

    industry_col = None
    for col in df.columns:
        if any(x in col.lower() for x in ["industry", "sector", "vertical"]):
            industry_col = col
            break

    if not industry_col:
        return df, {"error": "No industry column found"}

    results = df[industry_col].apply(lambda x: classify_industry(str(x)) if pd.notna(x) else classify_industry(""))

    df["naics_code"] = results.apply(lambda x: x.get("naics", ""))
    df["sic_code"] = results.apply(lambda x: x.get("sic", ""))
    df["industry_standardized"] = results.apply(lambda x: x.get("name", ""))
    df["industry_confidence"] = results.apply(lambda x: x.get("confidence", 0))

    classified = sum(1 for r in results if r.get("confidence", 0) > 0.5)

    return df, {
        "records_processed": len(df),
        "classified_count": classified,
        "classification_rate": round(classified / max(len(df), 1) * 100, 1),
        "top_industries": df["industry_standardized"].value_counts().head(10).to_dict(),
    }


def get_naics_sector(code: str) -> str:
    """Get NAICS sector name from code."""
    if not code or len(code) < 2:
        return "Unknown"
    return NAICS_SECTORS.get(code[:2], "Unknown")
