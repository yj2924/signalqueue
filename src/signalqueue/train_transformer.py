"""Fine-tune DistilBERT to route complaint narratives to product groups. OPTIONAL (M5).

Needs the deep-learning extra and preferably a GPU:

    uv sync --extra deep-learning
    uv run python -m signalqueue.train_transformer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from signalqueue.config import load_config
from signalqueue.preprocess import PRODUCT_GROUPS


def fine_tune(
    sample: pd.DataFrame, cfg: dict, output_dir: str, max_train: int | None = None
) -> dict:
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as err:  # pragma: no cover - optional dependency
        raise SystemExit("Install the extra first: uv sync --extra deep-learning") from err

    t = cfg["transformer"]
    tok = AutoTokenizer.from_pretrained(t["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        t["model_name"], num_labels=len(PRODUCT_GROUPS)
    )

    def to_dataset(df: pd.DataFrame) -> Dataset:
        d = Dataset.from_pandas(df[["text", "label"]].reset_index(drop=True))
        return d.map(
            lambda b: tok(b["text"], truncation=True, max_length=t["max_length"]), batched=True
        )

    train = sample[sample["split"] == "train"]
    if max_train and len(train) > max_train:  # CPU budget: fine-tune on a subsample
        train = train.sample(max_train, random_state=cfg["project"]["random_seed"])
    train_ds = to_dataset(train)
    val_ds = to_dataset(sample[sample["split"] == "validation"])

    def metrics(eval_pred):
        logits, labels = eval_pred
        return {"macro_f1": f1_score(labels, np.argmax(logits, axis=1), average="macro")}

    args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"],
        num_train_epochs=t["epochs"],
        learning_rate=t["learning_rate"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=cfg["project"]["random_seed"],
        use_cpu=not torch.cuda.is_available() and not torch.backends.mps.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        compute_metrics=metrics,
    )
    trainer.train()
    trainer.save_model(output_dir)
    return trainer.evaluate()


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT")
    parser.add_argument("--sample", default=cfg["data"]["sample_path"])
    parser.add_argument("--out", default=str(Path(cfg["paths"]["models"]) / "distilbert"))
    parser.add_argument("--max-train", type=int, default=None)
    args = parser.parse_args(argv)
    result = fine_tune(pd.read_parquet(args.sample), cfg, args.out, args.max_train)
    out = Path(cfg["paths"]["reports"]) / "transformer_results.json"
    out.write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
