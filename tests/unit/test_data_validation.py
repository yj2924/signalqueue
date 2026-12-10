"""Data validation rules of the ingestion step (lecture: test data quality, not only code)."""

import pandas as pd

from signalqueue.ingest import RENAME, quality_check


def raw_chunk(rows: list[dict]) -> pd.DataFrame:
    base = {
        "Complaint ID": "1",
        "Date received": "2024-05-01",
        "Date sent to company": "2024-05-02",
        "Product": "Credit card",
        "Company": "BANK A",
        "Consumer complaint narrative": "They charged me twice.",
        "Timely response?": "Yes",
    }
    df = pd.DataFrame([{**base, **r} for r in rows])
    return df.rename(columns=RENAME)


def test_each_rule_rejects_one_row():
    chunk = raw_chunk(
        [
            {"Complaint ID": "1"},
            {"Complaint ID": "abc"},
            {"Complaint ID": "3", "Date received": "2024-02-31"},
            {"Complaint ID": "4", "Product": None},
            {"Complaint ID": "5", "Company": None},
            {"Complaint ID": "1"},
        ]
    )
    valid, rejected, counts = quality_check(chunk)
    assert valid["complaint_id"].tolist() == [1]
    assert counts == {
        "invalid_complaint_id": 1,
        "invalid_date_received": 1,
        "missing_product": 1,
        "missing_company": 1,
        "duplicate_complaint_id": 1,
    }
    assert len(rejected) == 5


def test_duplicates_across_chunks():
    seen: set[int] = set()
    quality_check(raw_chunk([{"Complaint ID": "7"}]), seen)
    valid, _, counts = quality_check(
        raw_chunk([{"Complaint ID": "7"}, {"Complaint ID": "8"}]), seen
    )
    assert valid["complaint_id"].tolist() == [8]
    assert counts["duplicate_complaint_id"] == 1


def test_types_and_derived_columns():
    valid, _, _ = quality_check(
        raw_chunk(
            [
                {"Complaint ID": "1", "Timely response?": "No"},
                {
                    "Complaint ID": "2",
                    "Date sent to company": "2024-04-01",
                    "Consumer complaint narrative": None,
                },
            ]
        )
    )
    assert valid["timely_response"].tolist() == [False, True]
    assert valid["has_narrative"].tolist() == [True, False]
    assert valid["date_inconsistent"].tolist() == [False, True]
    assert set(valid["product_group"]) == {"credit_card"}
    assert valid["year"].tolist() == [2024, 2024]
