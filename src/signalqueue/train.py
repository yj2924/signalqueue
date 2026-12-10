"""Train the complaint-routing classifiers and track them with MLflow.

Task: read a complaint narrative and predict its product group (credit reporting, debt
collection, mortgage, credit card, bank account, payments, student loan, vehicle loan,
personal loan). This is the routing step of SignalQueue: every new complaint is sent to the
right product team before themes are detected. The CFPB product field is the label; it is
chosen by the consumer, so it is a noisy proxy rather than an expert annotation.

M0  Dummy classifier            majority-class prediction (baseline)
M1  Multinomial Naive Bayes     TF-IDF + probabilistic classification
M2  Logistic regression         TF-IDF + regularized multinomial regression
M3  Hashing + SGD (optional)    feature hashing + linear model (see also train_online.py)
M4  LightGBM                    TF-IDF + truncated SVD + gradient boosting

TF-IDF uses scikit-learn's smoothed IDF: IDF(t) = log((1 + N) / (1 + DF(t))) + 1.
Models are fitted on the 'train' split and compared on the 'validation' split with macro-F1;
the 'test' split is only used in evaluate.py.

    uv run python -m signalqueue.train
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from signalqueue.config import load_config

MODEL_NAMES = ["dummy", "naive_bayes", "logistic_regression", "hashing_sgd", "lightgbm"]


def _tfidf(cfg: dict) -> TfidfVectorizer:
    t = cfg["tfidf"]
    return TfidfVectorizer(
        max_features=t["max_features"],
        min_df=t["min_df"],
        max_df=t["max_df"],
        ngram_range=tuple(t["ngram_range"]),
        sublinear_tf=t.get("sublinear_tf", True),
    )


def build_model(name: str, cfg: dict) -> Pipeline:
    """Return an unfitted scikit-learn pipeline for one of MODEL_NAMES."""
    seed = cfg["project"]["random_seed"]
    if name == "dummy":
        return Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    if name == "naive_bayes":
        return Pipeline(
            [("tfidf", _tfidf(cfg)), ("clf", MultinomialNB(alpha=cfg["naive_bayes"]["alpha"]))]
        )
    if name == "logistic_regression":
        lr = cfg["logistic_regression"]
        # scikit-learn >= 1.10 replaces C by alpha = 1 / C (same model, different name)
        strength = (
            {"alpha": 1.0 / lr["C"]}
            if "alpha" in inspect.signature(LogisticRegression).parameters
            else {"C": lr["C"]}
        )
        clf = LogisticRegression(
            **strength, max_iter=lr["max_iter"], class_weight=lr["class_weight"], random_state=seed
        )
        return Pipeline([("tfidf", _tfidf(cfg)), ("clf", clf)])
    if name == "hashing_sgd":
        o = cfg["online"]
        return Pipeline(
            [
                (
                    "hash",
                    HashingVectorizer(
                        n_features=o["n_features"],
                        ngram_range=(1, 2),
                        alternate_sign=False,
                        norm=None,
                    ),
                ),
                ("tfidf", TfidfTransformer(sublinear_tf=True)),
                (
                    "clf",
                    SGDClassifier(
                        loss="log_loss",
                        alpha=o["alpha"],
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        g = cfg["lightgbm"]
        tfidf = _tfidf(cfg)
        n_comp = g["svd_components"]
        return Pipeline(
            [
                ("tfidf", tfidf),
                ("svd", TruncatedSVD(n_components=n_comp, random_state=seed)),
                (
                    "clf",
                    LGBMClassifier(
                        n_estimators=g["n_estimators"],
                        learning_rate=g["learning_rate"],
                        num_leaves=g["num_leaves"],
                        class_weight=g["class_weight"],
                        random_state=seed,
                        verbose=-1,
                    ),
                ),
            ]
        )
    raise ValueError(f"unknown model: {name}")


def _flat_params(name: str, cfg: dict) -> dict[str, Any]:
    keys = {
        "naive_bayes": ["tfidf", "naive_bayes"],
        "logistic_regression": ["tfidf", "logistic_regression"],
        "hashing_sgd": ["online"],
        "lightgbm": ["tfidf", "lightgbm"],
        "dummy": [],
    }[name]
    return {f"{k}.{p}": str(v) for k in keys for p, v in cfg[k].items()}


def train_models(
    sample: pd.DataFrame,
    cfg: dict,
    models: list[str] | None = None,
    use_mlflow: bool = True,
) -> dict[str, dict]:
    """Fit each model on the train split, score macro-F1 on validation, save it to models/."""
    models = models or MODEL_NAMES
    train = sample[sample["split"] == "train"]
    val = sample[sample["split"] == "validation"]
    if train.empty or val.empty:
        raise ValueError("sample needs both 'train' and 'validation' rows")
    out_dir = Path(cfg["paths"]["models"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_mlflow:
        import mlflow

        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    results = {}
    for name in models:
        model = build_model(name, cfg)
        if name == "lightgbm":  # SVD needs fewer components than features on small samples
            n_feat = len(model.named_steps["tfidf"].fit(train["text"]).vocabulary_)
            model.set_params(
                svd__n_components=max(2, min(cfg["lightgbm"]["svd_components"], n_feat - 1))
            )
        t0 = time.perf_counter()
        model.fit(train["text"], train["label"])
        fit_seconds = time.perf_counter() - t0
        pred = model.predict(val["text"])
        metrics = {
            "val_macro_f1": float(f1_score(val["label"], pred, average="macro", zero_division=0)),
            "val_accuracy": float((pred == val["label"].to_numpy()).mean()),
            "fit_seconds": fit_seconds,
            "n_train": len(train),
            "n_validation": len(val),
        }
        path = out_dir / f"{name}.joblib"
        joblib.dump(model, path)
        results[name] = {**metrics, "model_path": str(path)}
        if use_mlflow:
            import mlflow

            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, **_flat_params(name, cfg)})
                mlflow.log_metrics(metrics)
                mlflow.log_artifact(str(path))
        print(f"{name:20s} val macro-F1 = {metrics['val_macro_f1']:.4f}  ({fit_seconds:.1f}s)")
    return results


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Train complaint-routing classifiers")
    parser.add_argument("--sample", default=cfg["data"]["sample_path"])
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    sample = pd.read_parquet(args.sample)
    results = train_models(sample, cfg, args.models, use_mlflow=not args.no_mlflow)
    out = Path(cfg["paths"]["reports"]) / "validation_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
