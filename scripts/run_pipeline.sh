#!/usr/bin/env bash
# End-to-end pipeline: raw CFPB exports -> Parquet -> EDA -> sample -> routing models
# -> themes -> spikes -> priority -> evidence cards / action queue.
set -euo pipefail
export MLFLOW_DISABLE_AGENT_HINT=1

echo "Step 1: Ingest and validate raw exports"
uv run python -m signalqueue.ingest

echo "Step 2: Exploratory data analysis"
uv run python -m signalqueue.eda --benchmark

echo "Step 3: Build the modelling sample (hash sample, temporal split)"
uv run python -m signalqueue.sample

echo "Step 4: Train routing models (MLflow tracking)"
uv run python -m signalqueue.train

echo "Step 5: Evaluate models on the test period"
uv run python -m signalqueue.evaluate --model logistic_regression --learning-curve
uv run python -m signalqueue.evaluate --model lightgbm

echo "Step 6: Complaint themes (topic clustering)"
uv run python -m signalqueue.topics

echo "Step 7: Spike detection and backtest"
uv run python -m signalqueue.spikes

echo "Step 8: Priority score"
uv run python -m signalqueue.priority

echo "Step 9: Evidence cards and action queue"
uv run python -m signalqueue.cards --top 15

echo "Step 10: Tests"
uv run pytest -v

echo "***** Pipeline completed *****"
