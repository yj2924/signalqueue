"""Online (incremental) learning over all narrative complaints. OPTIONAL (M3).

The other models are fitted on a 10% sample in memory. Here every narrative complaint is
streamed from Parquet in batches. Hashing trick: each token t goes to column j = h(t) mod D
of a fixed D-dimensional space, so no vocabulary is stored and each batch can be vectorised
on its own. The SGD classifier is updated batch by batch with partial_fit.

    uv run python -m signalqueue.train_online
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score

from signalqueue.config import load_config
from signalqueue.preprocess import LABEL_INDEX, PRODUCT_GROUPS, add_model_columns
from signalqueue.sample import temporal_split

CLASSES = np.arange(len(PRODUCT_GROUPS))
COLUMNS = ["complaint_id", "date_received", "product_group", "narrative"]


def stream_batches(processed_path: str, cfg: dict, batch_size: int, seed: int = 0):
    """Yield shuffled, labelled narrative batches that mix all product groups.

    The Parquet data is partitioned by product group, so reading it in file order would
    feed SGD one class at a time and each class would overwrite what was learned before.
    Every ingestion chunk was written as one file per product group with the same file
    name prefix, so the files that share a prefix together hold one complete slice of
    complaints with the natural class mix. These slices are visited in random order, rows
    are collected until there are at least `batch_size`, and the buffer is shuffled before
    it is yielded.
    """
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    start = pd.Timestamp(cfg["data"]["start_date"]).date()
    flt = (pc.field("has_narrative") == True) & (  # noqa: E712
        pc.field("date_received") >= start
    )
    slices: dict[str, list] = {}
    for fragment in dataset.get_fragments():
        prefix = Path(fragment.path).name.split("-")[0]
        slices.setdefault(prefix, []).append(fragment)
    rng = np.random.default_rng(seed)
    keys = sorted(slices)
    order = [keys[i] for i in rng.permutation(len(keys))]
    s = cfg["split"]

    def finish(parts: list[pd.DataFrame]) -> pd.DataFrame:
        df = pd.concat(parts, ignore_index=True)
        df["product_group"] = df["product_group"].astype(str)
        df = add_model_columns(df)
        df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
        df["split"] = temporal_split(df["date_received"], s["validation_start"], s["test_start"])
        return df

    buffer, n = [], 0
    for key in order:
        for fragment in slices[key]:
            table = fragment.to_table(
                columns=[c for c in COLUMNS if c != "product_group"],
                filter=flt,
                schema=dataset.schema,
            )
            if table.num_rows == 0:
                continue
            part = table.to_pandas()
            part_keys = ds.get_partition_keys(fragment.partition_expression)
            part["product_group"] = part_keys["product_group"]
            buffer.append(part)
            n += len(part)
        if n >= batch_size:
            df = finish(buffer)
            buffer, n = [], 0
            if len(df):
                yield df
    if buffer:
        df = finish(buffer)
        if len(df):
            yield df


def class_weights(processed_path: str, cfg: dict) -> dict[int, float]:
    """'Balanced' class weights N / (K * n_k) from the training period, computed by a count
    over Parquet (partial_fit cannot use class_weight='balanced', which needs all labels)."""
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    flt = (
        (pc.field("has_narrative") == True)  # noqa: E712
        & (pc.field("date_received") >= pd.Timestamp(cfg["data"]["start_date"]).date())
        & (pc.field("date_received") < pd.Timestamp(cfg["split"]["validation_start"]).date())
    )
    counts = (
        dataset.to_table(columns=["product_group"], filter=flt)["product_group"]
        .value_counts()
        .to_pylist()
    )
    n = {LABEL_INDEX[c["values"]]: c["counts"] for c in counts if c["values"] in LABEL_INDEX}
    total, k = sum(n.values()), len(n)
    return {c: total / (k * n.get(c, total)) if c in n else 1.0 for c in CLASSES.tolist()}


def train_online(processed_path: str, cfg: dict) -> dict:
    o = cfg["online"]
    vec = HashingVectorizer(n_features=o["n_features"], ngram_range=(1, 2), alternate_sign=False)
    clf = SGDClassifier(
        loss="log_loss",
        alpha=o["alpha"],
        class_weight=class_weights(processed_path, cfg),
        random_state=cfg["project"]["random_seed"],
    )
    seen = 0
    for epoch in range(o["epochs"]):
        for df in stream_batches(processed_path, cfg, o["batch_size"], seed=epoch):
            tr = df[df["split"] == "train"]
            if len(tr):
                clf.partial_fit(vec.transform(tr["text"]), tr["label"], classes=CLASSES)
                seen += len(tr)
    y_true, y_pred = [], []
    for df in stream_batches(processed_path, cfg, o["batch_size"]):
        va = df[df["split"] == "validation"]
        if len(va):
            y_true.extend(va["label"])
            y_pred.extend(clf.predict(vec.transform(va["text"])))
    out_dir = Path(cfg["paths"]["models"])
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "classifier": clf}, out_dir / "online_sgd.joblib")
    return {
        "train_rows_processed": seen,
        "validation_rows": len(y_true),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro")) if y_true else None,
    }


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Hashing + SGD online training")
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    args = parser.parse_args(argv)
    result = train_online(args.processed_path, cfg)
    out = Path(cfg["paths"]["reports"]) / "online_training.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
