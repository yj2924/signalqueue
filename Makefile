.PHONY: setup download ingest eda sample train online transformer evaluate \
	topics spikes priority cards queue test lint format mlflow pipeline

MODEL ?= logistic_regression

setup:
	uv sync --locked

download:
	bash scripts/download_data.sh

ingest:
	uv run python -m signalqueue.ingest

eda:
	uv run python -m signalqueue.eda

sample:
	uv run python -m signalqueue.sample

train:
	uv run python -m signalqueue.train

online:
	uv run python -m signalqueue.train_online

transformer:
	uv sync --extra deep-learning
	uv run python -m signalqueue.train_transformer

evaluate:
	uv run python -m signalqueue.evaluate --model $(MODEL) --learning-curve

topics:
	uv run python -m signalqueue.topics

spikes:
	uv run python -m signalqueue.spikes

priority:
	uv run python -m signalqueue.priority

cards:
	uv run python -m signalqueue.cards --top 15

queue: topics spikes priority cards

test:
	uv run pytest -v

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

mlflow:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000

pipeline:
	bash scripts/run_pipeline.sh
