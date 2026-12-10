"""Reproducible hash sampling and train / validation / test splits for the narrative classifier.

Python equivalent of the Athena queries in the lecture:

    -- about 10% of narrative complaints, always the same ones
    WHERE has_narrative
      AND ABS(from_big_endian_64(xxhash64(to_utf8(CAST(complaint_id AS VARCHAR))))) % 10000 < 1000

Splits:
- temporal (default): train before validation_start, validation until test_start, test after.
  The model is always evaluated on complaints filed after the ones it learned from, which is
  how it would be used in production.
- company: hash of the company name (80 / 10 / 10), so every company's complaints sit in one
  partition and the score is not inflated by company-specific wording.
(This module uses a 64-bit BLAKE2 hash; Athena uses xxhash64. Both are close to uniform.)

    uv run python -m signalqueue.sample
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from signalqueue.config import load_config
from signalqueue.eda import hash64
from signalqueue.preprocess import add_model_columns

KEEP = [
    "complaint_id",
    "date_received",
    "product_group",
    "product",
    "issue",
    "sub_issue",
    "company",
    "state",
    "company_response",
    "timely_response",
    "narrative",
]


def hash_bucket(value: object, modulus: int) -> int:
    """Bucket in [0, modulus) from the 64-bit hash of str(value)."""
    return hash64(str(value)) % modulus


def in_sample(complaint_id: object, fraction: float) -> bool:
    """True for about `fraction` of complaints, always the same ones for the same id."""
    return hash_bucket(complaint_id, 10_000) < round(fraction * 10_000)


def company_split(company: object, train: float = 0.8, validation: float = 0.1) -> str:
    """Company-level split: 'train', 'validation' or 'test'."""
    b = hash_bucket(company, 100)
    if b < round(train * 100):
        return "train"
    if b < round((train + validation) * 100):
        return "validation"
    return "test"


def temporal_split(dates: pd.Series, validation_start: str, test_start: str) -> pd.Series:
    """'train' before validation_start, 'validation' before test_start, 'test' after."""
    d = pd.to_datetime(dates)
    v, t = pd.Timestamp(validation_start), pd.Timestamp(test_start)
    out = pd.Series("train", index=dates.index)
    out[(d >= v) & (d < t)] = "validation"
    out[d >= t] = "test"
    return out


def build_sample(
    processed_path: str,
    cfg: dict,
    fraction: float | None = None,
    split_mode: str | None = None,
    batch_size: int = 200_000,
) -> pd.DataFrame:
    """Scan narrative complaints in batches, keep the hash sample, add text, label and split."""
    fraction = cfg["data"]["sample_fraction"] if fraction is None else fraction
    split_mode = split_mode or cfg["split"]["mode"]
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    flt = (pc.field("has_narrative") == True) & (  # noqa: E712
        pc.field("date_received") >= pd.Timestamp(cfg["data"]["start_date"]).date()
    )
    parts = []
    for batch in dataset.to_batches(columns=KEEP, filter=flt, batch_size=batch_size):
        df = batch.to_pandas()
        keep = df["complaint_id"].map(lambda c: in_sample(c, fraction))
        if keep.any():
            parts.append(df[keep])
    if not parts:
        raise ValueError("sample is empty: increase data.sample_fraction")
    sample = pd.concat(parts, ignore_index=True)
    sample["product_group"] = sample["product_group"].astype(str)
    sample = add_model_columns(sample, cfg["labels"]["target"])
    if split_mode == "temporal":
        s = cfg["split"]
        sample["split"] = temporal_split(
            sample["date_received"], s["validation_start"], s["test_start"]
        )
    elif split_mode == "company":
        s = cfg["split"]
        sample["split"] = sample["company"].map(
            lambda c: company_split(c, s["train"], s["validation"])
        )
    else:
        raise ValueError(f"unknown split mode: {split_mode}")
    return sample


def summarize(sample: pd.DataFrame) -> dict:
    """Rows, date range and class shares per split (class imbalance check)."""
    out = {}
    for split, g in sample.groupby("split"):
        shares = g["label_name"].value_counts(normalize=True)
        out[split] = {
            "rows": int(len(g)),
            "date_min": str(g["date_received"].min()),
            "date_max": str(g["date_received"].max()),
            "class_share": {k: round(float(v), 4) for k, v in shares.items()},
        }
    return out


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Hash sample and train/validation/test split")
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    parser.add_argument("--fraction", type=float, default=cfg["data"]["sample_fraction"])
    parser.add_argument(
        "--split-mode", choices=["temporal", "company"], default=cfg["split"]["mode"]
    )
    parser.add_argument("--out", default=cfg["data"]["sample_path"])
    args = parser.parse_args(argv)
    sample = build_sample(args.processed_path, cfg, args.fraction, args.split_mode)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.out, index=False)
    summary = summarize(sample)
    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "sample_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
