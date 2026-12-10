"""Evaluate a trained routing classifier on the held-out test split.

macro-F1 is the primary metric: the average of the per-class F1 scores, so small product
groups (student loans, payments) count as much as credit reporting, which is most of the
volume.

    F1_k = 2 * Precision_k * Recall_k / (Precision_k + Recall_k),   F1_macro = (1/K) * sum_k F1_k

The report contains per-class precision / recall / F1, the confusion matrix, a 95% cluster
bootstrap interval for macro-F1 (resampling companies, because complaints about the same
company are not independent), prediction time, and optionally a learning curve.

    uv run python -m signalqueue.evaluate --model logistic_regression
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)

from signalqueue.config import load_config  # noqa: E402
from signalqueue.preprocess import LABEL_NAMES  # noqa: E402
from signalqueue.train import MODEL_NAMES  # noqa: E402


def cluster_bootstrap_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    clusters: np.ndarray,
    labels: list[int],
    n_boot: int = 300,
    seed: int = 42,
) -> tuple[float, float]:
    """95% percentile interval for macro-F1, resampling whole clusters (companies)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(clusters)
    order = np.argsort(codes, kind="stable")
    bounds = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    groups = [order[bounds[k] : bounds[k + 1]] for k in range(len(uniq))]
    scores = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(uniq), len(uniq))])
        scores.append(
            f1_score(y_true[idx], y_pred[idx], average="macro", labels=labels, zero_division=0)
        )
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def learning_curve(
    model,
    train: pd.DataFrame,
    val: pd.DataFrame,
    fractions=(0.05, 0.1, 0.25, 0.5, 1.0),
    seed: int = 42,
) -> list[dict]:
    """Validation macro-F1 when the model is refitted on growing fractions of the train split."""
    rows = []
    for frac in fractions:
        sub = train.sample(frac=frac, random_state=seed) if frac < 1 else train
        if sub["label"].nunique() < 2:
            continue
        m = clone(model)
        try:
            m.fit(sub["text"], sub["label"])
        except ValueError:  # vocabulary too small for min_df on tiny subsets
            continue
        f1 = f1_score(val["label"], m.predict(val["text"]), average="macro", zero_division=0)
        rows.append({"fraction": frac, "n_train": int(len(sub)), "val_macro_f1": float(f1)})
    return rows


def evaluate(
    model_name: str, sample: pd.DataFrame, cfg: dict, with_learning_curve: bool = False
) -> dict:
    """Score a saved model on the test split and write the report and figures."""
    model = joblib.load(Path(cfg["paths"]["models"]) / f"{model_name}.joblib")
    test = sample[sample["split"] == "test"]
    if test.empty:
        raise ValueError("sample has no 'test' rows")
    t0 = time.perf_counter()
    pred = model.predict(test["text"])
    predict_seconds = time.perf_counter() - t0
    y = test["label"].to_numpy()
    labels = sorted(set(sample["label"]))
    names = [LABEL_NAMES[c] for c in labels]

    per_class = classification_report(
        y, pred, labels=labels, target_names=names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y, pred, labels=labels)
    lo, hi = cluster_bootstrap_macro_f1(
        y, pred, test["company"].to_numpy(), labels, seed=cfg["project"]["random_seed"]
    )
    report = {
        "model": model_name,
        "n_test": int(len(test)),
        "test_period": [str(test["date_received"].min()), str(test["date_received"].max())],
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "macro_f1_ci95_company_bootstrap": [lo, hi],
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "per_class": {k: per_class[k] for k in names},
        "labels": names,
        "confusion_matrix": cm.tolist(),
        "predict_seconds": predict_seconds,
        "predict_ms_per_complaint": 1000 * predict_seconds / len(test),
    }

    figures = Path(cfg["paths"]["figures"])
    figures.mkdir(parents=True, exist_ok=True)
    cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay(cm_norm, display_labels=names).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format=".2f"
    )
    ax.tick_params(axis="x", rotation=45)
    ax.set_title(f"{model_name}: test confusion matrix (row-normalised)")
    fig.tight_layout()
    fig.savefig(figures / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close(fig)

    if with_learning_curve:
        train = sample[sample["split"] == "train"]
        val = sample[sample["split"] == "validation"]
        curve = learning_curve(model, train, val)
        report["learning_curve"] = curve
        if curve:
            fig, ax = plt.subplots(figsize=(5.5, 3.6))
            ax.plot(
                [r["n_train"] for r in curve],
                [r["val_macro_f1"] for r in curve],
                marker="o",
                color="#2a6f97",
            )
            ax.set_xscale("log")
            ax.set_xlabel("training complaints (log scale)")
            ax.set_ylabel("validation macro-F1")
            ax.set_title(f"Learning curve: {model_name}")
            fig.tight_layout()
            fig.savefig(figures / f"learning_curve_{model_name}.png", dpi=150)
            plt.close(fig)

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / f"evaluation_{model_name}.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test split")
    parser.add_argument("--model", default="logistic_regression", choices=MODEL_NAMES)
    parser.add_argument("--sample", default=cfg["data"]["sample_path"])
    parser.add_argument("--learning-curve", action="store_true")
    args = parser.parse_args(argv)
    report = evaluate(args.model, pd.read_parquet(args.sample), cfg, args.learning_curve)
    keys = ["model", "n_test", "macro_f1", "macro_f1_ci95_company_bootstrap", "accuracy"]
    print(json.dumps({k: report[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
