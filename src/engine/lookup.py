"""Custom lookup tables — organizational standardization rules for field values."""

from __future__ import annotations

import pandas as pd


class LookupTable:
    """A named lookup table mapping input values to standardized output."""

    def __init__(self, name: str, mappings: dict[str, str] = None,
                 case_sensitive: bool = False):
        self.name = name
        self.mappings = mappings or {}
        self.case_sensitive = case_sensitive

    def add(self, key: str, value: str):
        self.mappings[key] = value

    def add_bulk(self, mappings: dict[str, str]):
        self.mappings.update(mappings)

    def lookup(self, value: str) -> str | None:
        if self.case_sensitive:
            return self.mappings.get(value)
        lower_map = {k.lower(): v for k, v in self.mappings.items()}
        return lower_map.get(str(value).lower())

    def apply_to_series(self, series: pd.Series) -> pd.Series:
        """Apply lookup table to a pandas Series, returning standardized values."""
        if self.case_sensitive:
            return series.map(lambda x: self.mappings.get(str(x), x) if pd.notna(x) else x)
        lower_map = {k.lower(): v for k, v in self.mappings.items()}
        return series.map(lambda x: lower_map.get(str(x).lower(), x) if pd.notna(x) else x)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "entries": len(self.mappings),
            "case_sensitive": self.case_sensitive,
            "mappings": self.mappings,
        }


class LookupManager:
    """Manages multiple lookup tables."""

    def __init__(self):
        self.tables: dict[str, LookupTable] = {}
        self._init_defaults()

    def _init_defaults(self):
        """Create built-in lookup tables."""
        # Country normalization
        country = LookupTable("country_standardization")
        country.add_bulk({
            "USA": "US", "U.S.A.": "US", "United States": "US",
            "United States of America": "US", "America": "US",
            "UK": "GB", "U.K.": "GB", "United Kingdom": "GB",
            "England": "GB", "Great Britain": "GB",
            "Canada": "CA", "Deutschland": "DE", "Germany": "DE",
            "France": "FR", "Frankreich": "FR",
            "Australia": "AU", "India": "IN", "Brasil": "BR", "Brazil": "BR",
            "Japan": "JP", "China": "CN", "Mexico": "MX",
            "Netherlands": "NL", "Holland": "NL",
            "Spain": "ES", "Italy": "IT", "Sweden": "SE",
            "Switzerland": "CH", "Norway": "NO", "Denmark": "DK",
            "Ireland": "IE", "New Zealand": "NZ",
            "Singapore": "SG", "Israel": "IL",
            "South Korea": "KR", "Korea": "KR",
            "United Arab Emirates": "AE", "UAE": "AE",
        })
        self.tables["country"] = country

        # Job title standardization
        title = LookupTable("title_standardization")
        title.add_bulk({
            "VP": "Vice President",
            "SVP": "Senior Vice President",
            "EVP": "Executive Vice President",
            "AVP": "Assistant Vice President",
            "CEO": "Chief Executive Officer",
            "CTO": "Chief Technology Officer",
            "CFO": "Chief Financial Officer",
            "COO": "Chief Operating Officer",
            "CMO": "Chief Marketing Officer",
            "CRO": "Chief Revenue Officer",
            "CIO": "Chief Information Officer",
            "CISO": "Chief Information Security Officer",
            "CPO": "Chief Product Officer",
            "CDO": "Chief Data Officer",
            "CLO": "Chief Legal Officer",
            "CSO": "Chief Strategy Officer",
            "Dir": "Director",
            "Sr": "Senior",
            "Jr": "Junior",
            "Mgr": "Manager",
            "Mktg": "Marketing",
            "Eng": "Engineering",
            "Dev": "Development",
            "Ops": "Operations",
            "Acct": "Account",
            "Exec": "Executive",
            "Admin": "Administrator",
            "Coord": "Coordinator",
            "Assoc": "Associate",
            "Rep": "Representative",
            "SDR": "Sales Development Representative",
            "BDR": "Business Development Representative",
            "AE": "Account Executive",
            "AM": "Account Manager",
            "CSM": "Customer Success Manager",
            "PM": "Product Manager",
            "SE": "Sales Engineer",
        })
        self.tables["title"] = title

        # Industry standardization
        industry = LookupTable("industry_standardization")
        industry.add_bulk({
            "Tech": "Technology",
            "IT": "Information Technology",
            "SaaS": "Software as a Service",
            "Fin": "Finance",
            "Fintech": "Financial Technology",
            "Healthcare": "Healthcare",
            "Pharma": "Pharmaceuticals",
            "Edu": "Education",
            "Edtech": "Education Technology",
            "Mfg": "Manufacturing",
            "Retail": "Retail & E-Commerce",
            "Ecommerce": "Retail & E-Commerce",
            "E-Commerce": "Retail & E-Commerce",
            "Media": "Media & Entertainment",
            "Telecom": "Telecommunications",
            "Auto": "Automotive",
            "Govt": "Government",
            "Non-profit": "Non-Profit",
            "Nonprofit": "Non-Profit",
            "Real Estate": "Real Estate",
            "PropTech": "Real Estate Technology",
            "Logistics": "Logistics & Supply Chain",
            "Insurance": "Insurance",
            "Insurtech": "Insurance Technology",
            "Legal": "Legal Services",
            "Legaltech": "Legal Technology",
            "Consulting": "Professional Services",
            "Agency": "Marketing & Advertising",
        })
        self.tables["industry"] = industry

        # Department classification
        dept = LookupTable("department_classification")
        dept.add_bulk({
            "Sales": "Sales",
            "Revenue": "Sales",
            "Business Development": "Sales",
            "Marketing": "Marketing",
            "Growth": "Marketing",
            "Demand Gen": "Marketing",
            "Content": "Marketing",
            "Engineering": "Engineering",
            "Development": "Engineering",
            "R&D": "Engineering",
            "Product": "Product",
            "Design": "Product",
            "UX": "Product",
            "Finance": "Finance",
            "Accounting": "Finance",
            "FP&A": "Finance",
            "HR": "Human Resources",
            "People": "Human Resources",
            "Talent": "Human Resources",
            "Recruiting": "Human Resources",
            "Operations": "Operations",
            "IT": "Information Technology",
            "Security": "Information Technology",
            "DevOps": "Information Technology",
            "Legal": "Legal",
            "Compliance": "Legal",
            "Customer Success": "Customer Success",
            "Support": "Customer Success",
            "CX": "Customer Success",
            "Executive": "Executive",
            "C-Suite": "Executive",
            "Leadership": "Executive",
        })
        self.tables["department"] = dept

    def create_table(self, name: str, mappings: dict = None,
                     case_sensitive: bool = False) -> LookupTable:
        table = LookupTable(name, mappings, case_sensitive)
        self.tables[name] = table
        return table

    def get_table(self, name: str) -> LookupTable | None:
        return self.tables.get(name)

    def delete_table(self, name: str) -> bool:
        if name in self.tables:
            del self.tables[name]
            return True
        return False

    def apply_table(self, df: pd.DataFrame, table_name: str,
                    column: str) -> pd.DataFrame:
        """Apply a lookup table to a DataFrame column."""
        table = self.tables.get(table_name)
        if not table or column not in df.columns:
            return df

        df = df.copy()
        df[f"{column}_standardized"] = table.apply_to_series(df[column])
        return df

    def apply_all_defaults(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Apply all relevant default lookups based on column names."""
        df = df.copy()
        applied = []

        # Country normalization
        for col in df.columns:
            if "country" in col.lower() and "standardized" not in col.lower():
                df[col] = self.tables["country"].apply_to_series(df[col])
                applied.append(f"country:{col}")
                break

        # Industry normalization
        for col in df.columns:
            if "industry" in col.lower() and "standardized" not in col.lower():
                df[col] = self.tables["industry"].apply_to_series(df[col])
                applied.append(f"industry:{col}")
                break

        return df, applied

    def list_tables(self) -> list[dict]:
        return [
            {"name": t.name, "entries": len(t.mappings), "case_sensitive": t.case_sensitive}
            for t in self.tables.values()
        ]
