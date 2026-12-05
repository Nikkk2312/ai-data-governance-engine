"""Data ingestion and initial profiling."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from engine import columns as cols

SUPPORTED_FORMATS = (".csv", ".tsv", ".txt", ".json", ".xlsx")

# Columns that look numeric but must stay text (leading zeros, plus signs, long digit runs)
_KEEP_AS_TEXT = ("phone", "mobile", "telephone", "fax", "zip", "postal", "postcode")


class DataLoadError(ValueError):
    """The file could not be read as a contact list. The message is safe to show to the user."""


def _text_columns(header: list) -> dict:
    return {c: str for c in header if any(k in str(c).lower() for k in _KEEP_AS_TEXT)}


def _read_csv(path: Path) -> pd.DataFrame:
    if path.stat().st_size == 0:
        raise DataLoadError("The file is empty.")

    with path.open("rb") as handle:
        head = handle.read(8192)
    if b"\x00" in head:
        raise DataLoadError("The file is not a text file. Save it as CSV and try again.")

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            first_line = head.decode(encoding, errors="strict" if encoding != "latin-1" else "replace").splitlines()[0]
        except UnicodeDecodeError:
            # the 8 KB window may have cut a character in half: retry leniently
            first_line = head.decode(encoding, errors="ignore").splitlines()[0] if head.strip() else ""
        except IndexError:
            raise DataLoadError("The file is empty.") from None
        # Work out the separator from the header row: comma, semicolon, tab or pipe
        separator = max([",", ";", "\t", "|"], key=first_line.count)
        if first_line.count(separator) == 0:
            separator = ","
        try:
            header = pd.read_csv(path, sep=separator, nrows=0, encoding=encoding)
            return pd.read_csv(path, sep=separator, encoding=encoding,
                               dtype=_text_columns(list(header.columns)))
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError:
            raise DataLoadError("The file is empty.") from None
        except (pd.errors.ParserError, ValueError) as exc:
            raise DataLoadError(f"The file could not be read as CSV: {exc}") from None
    raise DataLoadError(f"The file is not readable text: {last_error}")


def _read_json(path: Path) -> pd.DataFrame:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DataLoadError(f"The file is not valid JSON: {exc}") from None
    if isinstance(data, dict):
        for key in ("records", "data", "rows", "items", "contacts", "leads"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        raise DataLoadError("JSON files must hold a list of records, for example [{\"email\": \"...\"}, ...].")
    return pd.DataFrame(data)


def _read_xlsx(path: Path) -> pd.DataFrame:
    try:
        header = pd.read_excel(path, nrows=0)
        return pd.read_excel(path, dtype=_text_columns(list(header.columns)))
    except ImportError:
        raise DataLoadError("Reading .xlsx files needs the openpyxl package (pip install openpyxl).") from None
    except Exception as exc:
        raise DataLoadError(f"The file could not be read as an Excel workbook: {exc}") from None


def load_file(path: str | Path, sample_size: int | None = None,
              standardize_headers: bool = True) -> pd.DataFrame:
    """Load a data file into a DataFrame. Supports CSV (comma, semicolon or tab), JSON, XLSX.

    Well-known header spellings are renamed to the names the engine uses
    ("First Name" to ``first_name``, "Company Name" to ``company``); the map of
    what was renamed is kept in ``df.attrs["renamed_columns"]``. Pass
    ``standardize_headers=False`` to keep every header exactly as it is in the file.

    Raises ``DataLoadError`` (a ``ValueError``) with a plain message when the
    file is missing, empty, of an unsupported type or has no data rows.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_FORMATS:
        raise DataLoadError(
            f"Unsupported format: {suffix or 'no file extension'}. Use one of: {', '.join(SUPPORTED_FORMATS)}"
        )
    if not path.exists():
        raise DataLoadError(f"File not found: {path}")

    if suffix == ".json":
        df = _read_json(path)
    elif suffix == ".xlsx":
        df = _read_xlsx(path)
    else:
        df = _read_csv(path)

    # Tidy the header: trim names, drop empty unnamed columns and fully empty rows
    df.columns = [str(c).strip() for c in df.columns]
    unnamed = [c for c in df.columns if c.lower().startswith("unnamed:") and not df[c].map(cols.is_filled).any()]
    df = df.drop(columns=unnamed)

    if len(df.columns) == 0:
        raise DataLoadError("The file has no columns.")
    if len(df) > 0:
        # (an empty frame is skipped here: apply() on it returns a frame, not a row mask)
        has_value = df.apply(lambda row: any(cols.is_filled(v) for v in row), axis=1)
        df = df[has_value.astype(bool)].reset_index(drop=True)
    if len(df) == 0:
        raise DataLoadError("The file has column headers but no data rows.")

    if sample_size and sample_size < len(df):
        df = df.head(sample_size)

    renamed: dict[str, str] = {}
    if standardize_headers:
        # "First Name" -> first_name, "Company Name" -> company: the rest of the engine
        # looks columns up by these names. The map of what was renamed travels with the frame.
        df, renamed = cols.standardize_headers(df)
    df.attrs["renamed_columns"] = renamed

    return df


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate column-level profiling stats: the 'before' snapshot."""
    total_rows = len(df)
    profile = {
        "total_records": total_rows,
        "total_fields": len(df.columns),
        "columns": {},
    }

    for col in df.columns:
        series = df[col]
        filled = series.map(cols.is_filled)
        non_null = int(filled.sum())
        fill_rate = non_null / total_rows if total_rows > 0 else 0
        present = series[filled]

        col_profile = {
            "fill_rate": round(fill_rate, 4),
            "non_null_count": non_null,
            "null_count": int(total_rows - non_null),
            "distinct_values": int(present.nunique()),
            "dtype": str(series.dtype),
        }

        # Detect format anomalies for text columns
        if cols.is_text_column(series):
            col_profile["sample_values"] = [str(v) for v in present.head(5).tolist()]
            as_text = present.astype(str)
            anomalies = []
            if (as_text.str.isupper() & (as_text.str.len() > 3)).any():
                anomalies.append("contains_all_caps")
            if (as_text != as_text.str.strip()).any():
                anomalies.append("leading_or_trailing_spaces")
            if anomalies:
                col_profile["anomalies"] = anomalies

        profile["columns"][col] = col_profile

    return profile
