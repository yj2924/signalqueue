"""Ingest CFPB complaint exports and convert them to partitioned Parquet.

Input files are CSV or zipped CSV (complaints.csv.zip, or the monthly CCDB_Export_*.zip
files of the CFPB narratives archive) in a local folder or under an s3:// prefix. Each file
is read in chunks, so a multi-gigabyte export never has to fit into memory. Every chunk is
checked by data quality rules; failing rows go to a quarantine file with the rule name, valid
rows are typed and appended to a Parquet dataset partitioned by product_group.

    uv run python -m signalqueue.ingest
    uv run python -m signalqueue.ingest --raw-path s3://BUCKET/cfpb/raw/
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from signalqueue.config import load_config
from signalqueue.preprocess import product_group

RENAME = {
    "Date received": "date_received",
    "Product": "product",
    "Sub-product": "sub_product",
    "Issue": "issue",
    "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative",
    "Company public response": "company_public_response",
    "Company": "company",
    "State": "state",
    "ZIP code": "zip_code",
    "Tags": "tags",
    "Consumer consent provided?": "consumer_consent",
    "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response",
    "Timely response?": "timely_response",
    "Consumer disputed?": "consumer_disputed",
    "Complaint ID": "complaint_id",
}

SCHEMA = pa.schema(
    [
        ("complaint_id", pa.int64()),
        ("date_received", pa.date32()),
        ("date_sent_to_company", pa.date32()),
        ("year", pa.int16()),
        ("product", pa.string()),
        ("sub_product", pa.string()),
        ("issue", pa.string()),
        ("sub_issue", pa.string()),
        ("narrative", pa.string()),
        ("has_narrative", pa.bool_()),
        ("company_public_response", pa.string()),
        ("company", pa.string()),
        ("state", pa.string()),
        ("zip_code", pa.string()),
        ("tags", pa.string()),
        ("submitted_via", pa.string()),
        ("company_response", pa.string()),
        ("timely_response", pa.bool_()),
        ("date_inconsistent", pa.bool_()),
        ("product_group", pa.string()),
    ]
)
COLUMNS = [f.name for f in SCHEMA]


# ---------------------------------------------------------------- input files (local or S3)
def list_input_files(raw_path: str) -> list[str]:
    """Return the .csv / .zip files under a local folder or an s3:// prefix."""
    suffixes = (".csv", ".csv.zip", ".zip")
    if raw_path.startswith("s3://"):
        import boto3

        bucket, _, prefix = raw_path[5:].partition("/")
        s3 = boto3.client("s3")
        keys = []
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].lower().endswith(suffixes):
                    keys.append(f"s3://{bucket}/{obj['Key']}")
        return sorted(keys)
    return sorted(str(p) for p in Path(raw_path).glob("*") if p.name.lower().endswith(suffixes))


def _local_copy(path: str) -> tuple[str, bool]:
    """S3 objects are downloaded to a temporary file (zip archives cannot be streamed)."""
    if not path.startswith("s3://"):
        return path, False
    import boto3

    bucket, _, key = path[5:].partition("/")
    suffix = ".zip" if key.lower().endswith(".zip") else ".csv"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.close()
    boto3.client("s3").download_file(bucket, key, tmp.name)
    return tmp.name, True


def read_chunks(path: str, chunksize: int) -> Iterator[pd.DataFrame]:
    """Read one export in chunks, all columns as strings, with snake_case column names."""
    local, is_tmp = _local_copy(path)
    try:
        reader = pd.read_csv(
            local,
            dtype=str,
            chunksize=chunksize,
            compression="zip" if local.lower().endswith(".zip") else None,
            keep_default_na=False,
            na_values=[""],
            on_bad_lines="skip",
        )
        for chunk in reader:
            yield chunk.rename(columns=RENAME)
    finally:
        if is_tmp:
            Path(local).unlink(missing_ok=True)


# ---------------------------------------------------------------------- data quality checks
def quality_check(
    chunk: pd.DataFrame, seen_ids: set[int] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, Counter]:
    """Split a chunk into valid and rejected rows; return counts per rule.

    Rules (first failing rule wins): missing or non-numeric complaint_id, invalid
    date_received, missing product, missing company, duplicate complaint_id (inside the
    chunk and, with `seen_ids`, across earlier chunks and files).
    A company date before the received date is kept but flagged as date_inconsistent.
    """
    df = chunk.copy()
    for col in RENAME.values():
        if col not in df:
            df[col] = pd.NA
    cid = pd.to_numeric(df["complaint_id"], errors="coerce")
    received = pd.to_datetime(df["date_received"], errors="coerce", format="%Y-%m-%d")
    sent = pd.to_datetime(df["date_sent_to_company"], errors="coerce", format="%Y-%m-%d")

    dup = cid.duplicated(keep="first")
    if seen_ids:
        dup = dup | cid.isin(seen_ids)
    rules = [
        ("invalid_complaint_id", cid.isna()),
        ("invalid_date_received", received.isna()),
        ("missing_product", df["product"].isna()),
        ("missing_company", df["company"].isna()),
        ("duplicate_complaint_id", dup),
    ]
    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    for name, mask in rules:
        reason = reason.mask(reason.isna() & mask.fillna(False), name)
    ok = reason.isna()
    rejected = df[~ok].assign(reject_reason=reason[~ok])

    valid = df[ok].copy()
    valid["complaint_id"] = cid[ok].astype("int64")
    valid["date_received"] = received[ok].dt.date
    valid["date_sent_to_company"] = sent[ok].dt.date
    valid["year"] = received[ok].dt.year.astype("int16")
    valid["has_narrative"] = valid["narrative"].fillna("").str.strip().str.len() > 0
    valid["timely_response"] = valid["timely_response"].map({"Yes": True, "No": False})
    valid["date_inconsistent"] = (sent[ok] < received[ok]).fillna(False)
    valid["product_group"] = valid["product"].map(product_group)
    if seen_ids is not None:
        seen_ids.update(valid["complaint_id"].tolist())
    return valid[COLUMNS], rejected, Counter(rejected["reject_reason"].tolist())


def write_partitioned(valid: pd.DataFrame, out_dir: str) -> None:
    """Append valid rows to a Parquet dataset partitioned by product_group."""
    table = pa.Table.from_pandas(valid, schema=SCHEMA, preserve_index=False)
    pq.write_to_dataset(table, root_path=out_dir, partition_cols=["product_group"])


def ingest(raw_path: str, out_dir: str, chunksize: int = 250_000) -> dict:
    """Run ingestion over all input files and return a data quality summary."""
    files = list_input_files(raw_path)
    if not files:
        raise FileNotFoundError(f"no .csv or .zip files under {raw_path}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    quarantine = Path(out_dir).parent / "quarantine.csv"
    quarantine.unlink(missing_ok=True)

    summary = {
        "files": len(files),
        "rows_read": 0,
        "rows_valid": 0,
        "rows_with_narrative": 0,
        "date_inconsistent": 0,
        "rejected": Counter(),
    }
    seen: set[int] = set()
    for path in files:
        for chunk in read_chunks(path, chunksize):
            valid, rejected, counts = quality_check(chunk, seen)
            summary["rows_read"] += len(chunk)
            summary["rows_valid"] += len(valid)
            summary["rows_with_narrative"] += int(valid["has_narrative"].sum())
            summary["date_inconsistent"] += int(valid["date_inconsistent"].sum())
            summary["rejected"].update(counts)
            if len(valid):
                write_partitioned(valid, out_dir)
            if len(rejected):
                rejected.drop(columns=["narrative"], errors="ignore").to_csv(
                    quarantine, index=False, mode="a", header=not quarantine.exists()
                )
        print(f"ingested {path}: {summary['rows_valid']:,} valid rows so far")
    summary["rejected"] = dict(summary["rejected"])
    return summary


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="CFPB exports -> partitioned Parquet")
    parser.add_argument("--raw-path", default=cfg["data"]["raw_path"])
    parser.add_argument("--out", default=cfg["data"]["processed_path"])
    parser.add_argument("--chunksize", type=int, default=cfg["data"]["chunksize"])
    args = parser.parse_args(argv)
    summary = ingest(args.raw_path, args.out, args.chunksize)
    report = Path(cfg["paths"]["reports"]) / "data_quality.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
