"""End-to-end test: the complete pipeline on the real-data fixture (540 CFPB rows).

Covers CSV ingestion with validation, Parquet partitioning, EDA, hash sampling and the
temporal split, model training (with and without MLflow), evaluation, prediction, online
learning, topic clustering, spike detection, priority scoring and evidence cards, plus a
regression check that the text models beat the majority-class baseline.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest

from signalqueue.cards import build_cards, theme_names, to_markdown
from signalqueue.eda import make_figures, run_eda
from signalqueue.evaluate import evaluate
from signalqueue.ingest import ingest
from signalqueue.predict import load_model, predict_texts
from signalqueue.priority import score, theme_stats
from signalqueue.sample import build_sample, summarize
from signalqueue.spikes import detect_spikes, weekly_counts
from signalqueue.topics import assign_all, fit_topics, read_assignments, theme_name
from signalqueue.train import MODEL_NAMES, train_models
from signalqueue.train_online import train_online


@pytest.fixture
def pipeline(small_cfg):
    cfg = small_cfg
    summary = ingest(cfg["data"]["raw_path"], cfg["data"]["processed_path"], 200)
    sample = build_sample(cfg["data"]["processed_path"], cfg, fraction=1.0)
    return cfg, summary, sample


def test_ingest_validates_and_partitions(pipeline):
    cfg, summary, _ = pipeline
    assert summary["rows_read"] == 540
    assert summary["rows_valid"] == 535
    assert summary["rejected"] == {
        "invalid_complaint_id": 1,
        "invalid_date_received": 1,
        "missing_product": 1,
        "missing_company": 1,
        "duplicate_complaint_id": 1,
    }
    parts = {p.name for p in Path(cfg["data"]["processed_path"]).iterdir() if p.is_dir()}
    assert "product_group=credit_reporting" in parts and "product_group=payments" in parts
    dataset = ds.dataset(cfg["data"]["processed_path"], format="parquet", partitioning="hive")
    assert dataset.count_rows() == 535


def test_eda_on_parquet(pipeline):
    cfg, _, _ = pipeline
    stats = run_eda(cfg["data"]["processed_path"], batch_size=100)
    assert stats["n_complaints"] == 535
    assert 0 < stats["narrative_share"] < 1
    assert abs(stats["unique_companies_hll"] - stats["unique_companies_exact"]) <= max(
        3, 0.05 * stats["unique_companies_exact"]
    )
    assert 0 <= stats["cramers_v_group_response"] <= 1
    assert len(make_figures(stats, cfg["paths"]["figures"])) == 3


def test_sample_temporal_split(pipeline):
    _, _, sample = pipeline
    assert set(sample["split"]) == {"train", "validation", "test"}
    assert (sample["text"].str.len() > 0).all()
    assert pd.to_datetime(sample.loc[sample["split"] == "train", "date_received"]).max() < (
        pd.Timestamp("2024-07-01")
    )
    assert pd.to_datetime(sample.loc[sample["split"] == "test", "date_received"]).min() >= (
        pd.Timestamp("2025-07-01")
    )
    assert set(summarize(sample)) == {"train", "validation", "test"}


def test_train_evaluate_predict(pipeline):
    cfg, _, sample = pipeline
    results = train_models(sample, cfg, MODEL_NAMES, use_mlflow=False)
    assert set(results) == set(MODEL_NAMES)
    assert results["logistic_regression"]["val_macro_f1"] > results["dummy"]["val_macro_f1"] + 0.2

    report = evaluate("logistic_regression", sample, cfg, with_learning_curve=True)
    assert 0 <= report["macro_f1"] <= 1
    lo, hi = report["macro_f1_ci95_company_bootstrap"]
    assert lo <= hi
    assert np.array(report["confusion_matrix"]).sum() == report["n_test"]
    assert Path(cfg["paths"]["figures"], "confusion_matrix_logistic_regression.png").exists()
    saved = json.loads(
        Path(cfg["paths"]["reports"], "evaluation_logistic_regression.json").read_text()
    )
    assert saved["model"] == "logistic_regression"

    model = load_model("logistic_regression", cfg["paths"]["models"])
    preds = predict_texts(
        model,
        [
            "Experian still reports an account that is not mine on my credit report.",
            "The servicer raised my mortgage escrow payment and threatened foreclosure.",
        ],
    )
    assert len(preds) == 2
    for p in preds:
        assert p["probability_sum"] == pytest.approx(1.0)
    assert preds[0]["product_group"] == "credit_reporting"
    assert preds[1]["severity"] == {"home_or_wage_loss": True}


def test_mlflow_logging(pipeline):
    cfg, _, sample = pipeline
    train_models(sample, cfg, ["dummy"], use_mlflow=True)
    import mlflow

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment_name"]])
    assert isinstance(runs, pd.DataFrame) and len(runs) >= 1


def test_online_training(pipeline):
    cfg, _, _ = pipeline
    out = train_online(cfg["data"]["processed_path"], cfg)
    assert out["train_rows_processed"] > 0
    assert out["val_macro_f1"] is not None
    assert out["val_macro_f1"] > 0.1  # above the majority-class level on the fixture


def test_themes_spikes_priority_cards(pipeline):
    cfg, _, sample = pipeline
    models, report = fit_topics(sample, cfg)
    assert "credit_reporting" in models
    for group in report.values():
        assert 0 <= group["nmi_vs_issue"] <= 1
        assert group["purity_vs_issue"] >= group["baseline_purity_majority_issue"] - 1e-9
        for topic in group["topics"].values():
            topic["name"] = theme_name(topic["terms"])

    out = Path(cfg["data"]["processed_path"]).parent / "theme_assignments"
    n_rows, evidence = assign_all(
        cfg["data"]["processed_path"], models, cfg, out, evidence_from="2025-01-01"
    )
    assignments = read_assignments(out)
    assert (
        n_rows
        == len(assignments)
        == sum(len(d) for g, d in sample.groupby("product_group") if g in models)
    )
    assert assignments["similarity"].between(-1.0001, 1.0001).all()
    assert assignments["text_hash"].notna().all()
    assert len(evidence) > 0 and "narrative" in evidence

    weekly = weekly_counts(assignments)
    assert weekly.to_numpy().sum() == len(assignments)
    spikes = detect_spikes(weekly, cfg)
    assert set(spikes.columns) == {"theme", "week", "count", "baseline_median", "z"}

    as_of = weekly.columns[-1]
    window = read_assignments(out, start="2025-07-01", end="2025-12-31")
    assert len(window) and pd.to_datetime(window["date_received"]).min() >= pd.Timestamp(
        "2025-07-01"
    )
    scored = score(theme_stats(assignments, weekly, as_of, cfg), cfg)
    assert scored.loc[scored["eligible"], "priority"].between(0, 100).all()

    cards = build_cards(
        scored, assignments, evidence, weekly, theme_names({"groups": report}), as_of, cfg, top=5
    )
    assert 1 <= len(cards) <= 5
    assert [c["rank"] for c in cards] == sorted(c["rank"] for c in cards)
    assert all(len(c["evidence"]) >= 1 for c in cards)
    assert all(0 <= c["template_share"] <= 1 for c in cards)
    md = to_markdown(
        cards, {"window": cards[0]["window"], "themes_ranked": int(scored["eligible"].sum())}
    )
    assert md.startswith("# SignalQueue action queue") and "Evidence cards" in md


def test_online_batches_mix_classes(pipeline):
    from signalqueue.train_online import stream_batches

    cfg, _, sample = pipeline
    batches = list(stream_batches(cfg["data"]["processed_path"], cfg, batch_size=90))
    assert sum(len(b) for b in batches) == len(sample)
    assert batches[0]["label"].nunique() > 1
