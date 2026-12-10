"""Shared test fixtures: a small configuration that writes everything into a temp folder."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from signalqueue.config import load_config

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_csv() -> Path:
    """540 real CFPB rows (public domain) from three periods, plus 5 deliberately bad rows."""
    return FIXTURES / "complaints_small.csv"


@pytest.fixture
def small_cfg(tmp_path: Path) -> dict:
    """Project config scaled down for the fixture (no MLflow server needed)."""
    cfg = copy.deepcopy(load_config())
    cfg["tfidf"].update({"min_df": 1, "max_df": 1.0, "max_features": 3000})
    cfg["lightgbm"].update({"svd_components": 20, "n_estimators": 40, "num_leaves": 15})
    cfg["online"].update({"n_features": 2**12, "batch_size": 100, "epochs": 2})
    cfg["topics"].update({"n_topics_per_group": 3, "svd_components": 20, "min_docs_per_group": 20})
    cfg["priority"].update({"min_complaints": 3, "lookback_weeks": 4})
    cfg["spikes"].update({"baseline_weeks": 4, "min_weekly_count": 1})
    cfg["data"].update(
        {
            "raw_path": str(FIXTURES),
            "processed_path": str(tmp_path / "processed" / "complaints"),
            "sample_path": str(tmp_path / "samples" / "complaints.parquet"),
            "sample_fraction": 1.0,
            "chunksize": 200,
        }
    )
    cfg["paths"].update(
        {
            "models": str(tmp_path / "models"),
            "reports": str(tmp_path / "reports"),
            "figures": str(tmp_path / "reports" / "figures"),
        }
    )
    cfg["mlflow"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    return cfg
