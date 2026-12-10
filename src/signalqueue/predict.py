"""Command-line prediction: route a new complaint and flag its severity.

    uv run python -m signalqueue.predict --model logistic_regression \
        "They froze my account and I never received my refund."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from signalqueue.config import load_config
from signalqueue.preprocess import LABEL_NAMES, clean_narrative, severity_flags


def load_model(name: str, models_dir: str | Path):
    return joblib.load(Path(models_dir) / f"{name}.joblib")


def predict_texts(model, texts: list[str]) -> list[dict]:
    """Predicted product group, class probabilities (rows sum to 1) and severity flags."""
    cleaned = [clean_narrative(t) for t in texts]
    labels = model.predict(cleaned)
    proba = model.predict_proba(cleaned) if hasattr(model, "predict_proba") else None
    classes = [int(c) for c in model.classes_] if proba is not None else []
    out = []
    for i, text in enumerate(texts):
        row = {
            "text": text,
            "product_group": LABEL_NAMES[int(labels[i])],
            "severity": {k: v for k, v in severity_flags(text).items() if v},
        }
        if proba is not None:
            top = np.argsort(proba[i])[::-1][:3]
            row["top3"] = {LABEL_NAMES[classes[j]]: round(float(proba[i][j]), 4) for j in top}
            row["probability_sum"] = float(np.sum(proba[i]))
        out.append(row)
    return out


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Route complaint narratives")
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--model", default="logistic_regression")
    args = parser.parse_args(argv)
    model = load_model(args.model, cfg["paths"]["models"])
    print(json.dumps(predict_texts(model, args.texts), indent=2))


if __name__ == "__main__":
    main()
