"""Loading files: what a first-time user can throw at the loader, and what they are told."""

import json

import pandas as pd
import pytest

from engine import columns as cols
from engine.ingest import DataLoadError, load_file, profile_dataset


def write(tmp_path, name, content):
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_missing_file_says_so(tmp_path):
    with pytest.raises(DataLoadError, match="File not found"):
        load_file(tmp_path / "nope.csv")


def test_unsupported_type_lists_what_is_supported(tmp_path):
    with pytest.raises(DataLoadError, match="Unsupported format"):
        load_file(write(tmp_path, "notes.pdf", "%PDF"))


def test_empty_file(tmp_path):
    with pytest.raises(DataLoadError, match="empty"):
        load_file(write(tmp_path, "empty.csv", ""))


def test_header_row_without_data_rows(tmp_path):
    # Regression: this used to answer "The file has no columns."
    with pytest.raises(DataLoadError, match="no data rows"):
        load_file(write(tmp_path, "headers.csv", "email,first_name\n"))


def test_binary_file_named_csv(tmp_path):
    with pytest.raises(DataLoadError, match="not a text file"):
        load_file(write(tmp_path, "zip.csv", bytes([0x50, 0x4B, 3, 4, 0, 0, 255, 254, 0, 1])))


def test_invalid_json_and_json_that_is_not_a_list(tmp_path):
    with pytest.raises(DataLoadError, match="not valid JSON"):
        load_file(write(tmp_path, "bad.json", '{"a": 1'))
    with pytest.raises(DataLoadError, match="list of records"):
        load_file(write(tmp_path, "object.json", '{"a": 1}'))


def test_json_list_and_wrapped_list(tmp_path):
    rows = [{"email": "a@x.example", "first_name": "Asha"}, {"email": "b@x.example", "first_name": "Ben"}]
    assert len(load_file(write(tmp_path, "list.json", json.dumps(rows)))) == 2
    assert len(load_file(write(tmp_path, "wrapped.json", json.dumps({"records": rows})))) == 2


def test_file_that_is_not_a_workbook(tmp_path):
    with pytest.raises(DataLoadError, match="Excel workbook"):
        load_file(write(tmp_path, "fake.xlsx", "not a workbook"))


def test_excel_round_trip_keeps_phone_text(tmp_path):
    path = tmp_path / "list.xlsx"
    pd.DataFrame({"email": ["a@x.example"], "phone": ["0044207946095"]}).to_excel(path, index=False)
    df = load_file(path)
    assert df.loc[0, "phone"] == "0044207946095"


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_separator_is_worked_out_from_the_header(tmp_path, separator):
    text = separator.join(["email", "first_name", "company"]) + "\n" + separator.join(["a@x.example", "Asha", "X Co"]) + "\n"
    df = load_file(write(tmp_path, "list.csv", text))
    assert list(df.columns) == ["email", "first_name", "company"]
    assert df.loc[0, "company"] == "X Co"


def test_phone_and_postcode_columns_stay_text(tmp_path):
    # Leading zeros and plus signs must survive: 0044... is not the number 44...
    df = load_file(write(tmp_path, "list.csv", "email,phone,zip\na@x.example,00442079460958,02134\n"))
    assert df.loc[0, "phone"] == "00442079460958"
    assert df.loc[0, "zip"] == "02134"


def test_windows_encoded_file_is_read(tmp_path):
    df = load_file(write(tmp_path, "latin.csv", "email,first_name\na@x.example,Jos\xe9\n".encode("cp1252")))
    assert df.loc[0, "first_name"] == "Jos\xe9"


def test_byte_order_mark_does_not_end_up_in_the_first_header(tmp_path):
    df = load_file(write(tmp_path, "bom.csv", bytes([0xEF, 0xBB, 0xBF]) + b"email,first_name\na@x.example,Asha\n"))
    assert list(df.columns) == ["email", "first_name"]


def test_fully_blank_rows_and_unnamed_empty_columns_are_dropped(tmp_path):
    df = load_file(write(tmp_path, "gaps.csv", "email,first_name,\na@x.example,Asha,\n,,\nb@x.example,Ben,\n"))
    assert list(df.columns) == ["email", "first_name"]
    assert len(df) == 2


def test_sample_size_limits_rows(tmp_path):
    text = "email\n" + "".join(f"user{i}@x.example\n" for i in range(10))
    assert len(load_file(write(tmp_path, "ten.csv", text), sample_size=3)) == 3


# ---- header spellings ---------------------------------------------------------------

CRM_HEADER = "First Name,Last Name,Email Address,Company Name,Website URL,Phone Number,Job Title,Country/Region,Last Modified Date"


def test_crm_style_headers_are_renamed_to_engine_names(tmp_path):
    # Regression: with these headers nothing was recognised, so scores collapsed and every
    # pair of records in a company was sent to review.
    row = "Asha,Verma,asha@northwind-demo.example,Northwind Demo Inc.,northwind-demo.example,+1 415 555 0101,VP Sales,US,2026-11-30"
    df = load_file(write(tmp_path, "crm.csv", CRM_HEADER + "\n" + row + "\n"))
    assert list(df.columns) == ["first_name", "last_name", "email", "company", "website", "phone",
                                "title", "country", "last_modified"]
    assert df.attrs["renamed_columns"]["Company Name"] == "company"
    assert df.loc[0, "company"] == "Northwind Demo Inc."   # values are untouched


def test_headers_can_be_kept_as_they_are(tmp_path):
    df = load_file(write(tmp_path, "crm.csv", CRM_HEADER + "\nA,B,a@x.example,C,x.example,1,T,US,2026-01-01\n"),
                   standardize_headers=False)
    assert "First Name" in df.columns
    assert df.attrs["renamed_columns"] == {}


def test_two_columns_never_collapse_into_one():
    df = pd.DataFrame({"email": ["a@x.example"], "Email Address": ["b@x.example"], "E-mail": ["c@x.example"]})
    out, renamed = cols.standardize_headers(df)
    assert list(out.columns) == ["email", "Email Address", "E-mail"]
    assert renamed == {}
    assert out.loc[0, "Email Address"] == "b@x.example"


def test_unknown_headers_are_left_alone():
    df = pd.DataFrame({"SKU": ["A1"], "Lead Score (Old)": [3]})
    out, renamed = cols.standardize_headers(df)
    assert list(out.columns) == ["SKU", "Lead Score (Old)"]
    assert renamed == {}


@pytest.mark.parametrize("header, expected", [
    ("First Name", "first_name"), ("LAST-NAME", "last_name"), ("E-mail", "email"), ("Organisation", "company"),
    ("Web Site", "website"), ("Job Title", "title"), ("Country/Region", "country"), ("Updated At", "last_modified"),
    ("Number of Employees", "employees"), ("  Position  ", "title"), ("Favourite Colour", None),
])
def test_canonical_header(header, expected):
    assert cols.canonical_header(header) == expected


def test_engine_columns_are_not_mistaken_for_raw_email_columns():
    # Regression: "email_check_note" was picked up as an email column and scored as invalid.
    df = pd.DataFrame({"email": ["a@x.example"], "email_check_note": ["example or test domain"],
                       "email_category": ["unknown"], "email_normalized": ["a@x.example"]})
    assert cols.email_columns(df) == ["email"]
    assert cols.primary_email_column(df) == "email_normalized"


def test_profile_reports_fill_rates(tmp_path):
    df = load_file(write(tmp_path, "list.csv", "email,phone\na@x.example,\nb@x.example,+1 415 555 0101\n"))
    profile = profile_dataset(df)
    assert profile["total_records"] == 2
    assert profile["columns"]["email"]["fill_rate"] == 1.0
    assert profile["columns"]["phone"]["fill_rate"] == 0.5
    json.dumps(profile)   # plain Python values only
