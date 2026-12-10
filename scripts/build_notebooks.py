"""Generate the four analysis notebooks in notebooks/ (and optionally execute them).

    uv run --with nbformat --with nbclient python scripts/build_notebooks.py --execute

The notebooks read the outputs of the pipeline (reports/, data/samples/) so they stay short;
the logic lives in src/signalqueue and is covered by tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """import json
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
sys.path.insert(0, str(ROOT / "src"))


def load(name):
    return json.loads((REPORTS / name).read_text())"""

NOTEBOOKS = {
    "01_data_quality": [
        (
            "md",
            """# 01 Data quality

Source: CFPB Consumer Complaint Database, narrative archive exports 3-21 (complaints
received May 2021 - August 2026). The ingestion step (`signalqueue.ingest`) reads every
export in chunks, applies the validation rules below, writes valid rows to Parquet
partitioned by product group, and writes rejected rows to a quarantine file.

Validation rules (first failing rule wins):

1. `complaint_id` missing or not numeric
2. `date_received` not a valid date
3. `product` missing
4. `company` missing
5. `complaint_id` already seen (inside the chunk or in any earlier chunk / file)

`date_sent_to_company` earlier than `date_received` is kept but flagged
(`date_inconsistent`).""",
        ),
        ("code", SETUP),
        (
            "code",
            """quality = load("data_quality.json")
quality""",
        ),
        (
            "code",
            """eda = load("eda_summary.json")
missing = pd.Series(eda["missing_proportion"]).sort_values(ascending=False)
missing.to_frame("share missing").style.format("{:.1%}")""",
        ),
        (
            "md",
            """`narrative` is missing for most complaints: a narrative is published only when the
consumer consents, and the CFPB published fewer narratives from late 2025 and none after
August 2026. The modelling sample and the themes use only complaints with a narrative.""",
        ),
        (
            "code",
            """monthly = pd.DataFrame(eda["monthly"]).T
monthly["narrative_share"] = monthly["with_narrative"] / monthly["n"]
monthly.tail(14).style.format({"narrative_share": "{:.1%}"})""",
        ),
        (
            "code",
            """# The same rules on the test fixture: 540 real rows plus 5 deliberately broken rows
from signalqueue.ingest import RENAME, quality_check

raw = pd.read_csv(ROOT / "tests/fixtures/complaints_small.csv", dtype=str)
valid, rejected, counts = quality_check(raw.rename(columns=RENAME), set())
print(len(raw), "rows ->", len(valid), "valid;", dict(counts))""",
        ),
    ],
    "02_eda": [
        (
            "md",
            """# 02 Exploratory data analysis

All statistics are computed by streaming the Parquet dataset in batches
(`signalqueue.eda`), so memory use does not grow with the number of complaints.
The distinct-company count uses HyperLogLog (the algorithm behind Athena's
`approx_distinct`) and is compared with the exact count.""",
        ),
        ("code", SETUP),
        (
            "code",
            """eda = load("eda_summary.json")
{k: eda[k] for k in ["n_complaints", "n_with_narrative", "narrative_share",
                     "unique_companies_exact", "unique_companies_hll",
                     "hll_relative_standard_error", "top10_company_share",
                     "cramers_v_group_response"]}""",
        ),
        (
            "code",
            """display(Image(FIGURES / "complaints_by_product_group.png"))
display(Image(FIGURES / "monthly_volume.png"))
display(Image(FIGURES / "narrative_length.png"))""",
        ),
        (
            "code",
            """pd.Series(eda["by_product_group"]).sort_values(ascending=False).to_frame("complaints")""",
        ),
        ("code", """pd.DataFrame(eda["timely_rate_by_group_ci95"]).T.style.format("{:.4f}")"""),
        (
            "md",
            """Observations used later:

1. Credit reporting is most of the volume, so a classifier needs class weights and
   macro-F1, and a priority score must not be driven by volume alone.
2. Monthly volume rose about sevenfold between early 2023 and mid 2026 while narratives
   fell from late 2025: theme counts must be compared week to week within a theme (spike detection),
   and the analysis must stop before the narrative publication collapses.
3. The ten largest companies receive most complaints: a theme dominated by one company is
   flagged rather than treated as a market-wide product gap.""",
        ),
        ("code", """eda["cardinality_benchmark_company"]"""),
        (
            "code",
            """from signalqueue.eda import ATHENA_SQL
for name, sql in ATHENA_SQL.items():
    print(f"-- {name}\\n{sql}\\n")""",
        ),
    ],
    "03_statistical_models": [
        (
            "md",
            """# 03 Statistical models and the SignalQueue product layer

Part A, routing classifier: predict the product group from the narrative (M0 majority
class, M1 Multinomial Naive Bayes, M2 logistic regression, M3 hashing + SGD, M4 TF-IDF +
SVD + LightGBM). Temporal split: train before 2024-07-01, validation to 2025-06-30,
test from 2025-07-01. Metric: macro-F1.

Part B, product layer: themes (topic clustering), spikes, priority score, evidence cards.""",
        ),
        ("code", SETUP),
        (
            "code",
            """val = pd.DataFrame(load("validation_results.json")).T
val[["val_macro_f1", "val_accuracy", "fit_seconds", "n_train", "n_validation"]]""",
        ),
        ("md", "M3 trained out of core on every training narrative (hashing, `partial_fit`):"),
        ("code", 'load("online_training.json")'),
        (
            "code",
            """rows = []
for p in sorted(REPORTS.glob("evaluation_*.json")):
    r = json.loads(p.read_text())
    lo, hi = r["macro_f1_ci95_company_bootstrap"]
    rows.append({"model": r["model"], "test_macro_f1": r["macro_f1"], "ci95_low": lo,
                 "ci95_high": hi, "accuracy": r["accuracy"],
                 "ms_per_complaint": r["predict_ms_per_complaint"]})
pd.DataFrame(rows).set_index("model").round(4)""",
        ),
        (
            "code",
            """display(Image(FIGURES / "confusion_matrix_logistic_regression.png"))
display(Image(FIGURES / "learning_curve_logistic_regression.png"))""",
        ),
        (
            "code",
            """r = load("evaluation_logistic_regression.json")
pd.DataFrame(r["per_class"]).T.round(3)""",
        ),
        ("md", """## Part B: themes, spikes, priority"""),
        (
            "code",
            """topics = load("topics.json")
pd.DataFrame({g: {k: v for k, v in d.items() if k != "topics"}
              for g, d in topics["groups"].items()}).T.round(3)""",
        ),
        (
            "code",
            """spikes = load("spikes.json")
spikes""",
        ),
        (
            "code",
            """scores = pd.read_csv(REPORTS / "priority_scores.csv", index_col="theme")
cols = ["product_group", "n", "priority", "action", "owner", "growth_z",
        "severity_share", "response_gap", "top_company_share", "concentrated"]
scores[scores["eligible"]][cols].head(15).round(3)""",
        ),
        (
            "code",
            """display(Image(FIGURES / "action_queue_scores.png"))
display(Image(FIGURES / "top_theme_weekly.png"))""",
        ),
        ("code", """display(Markdown((REPORTS / "action_queue.md").read_text()[:6000]))"""),
    ],
    "04_transformer_models": [
        (
            "md",
            """# 04 Transformer models (optional)

Two optional transformer steps, not part of the default pipeline because they need
PyTorch and run slowly without a GPU:

1. M5, routing classifier: fine-tune `distilbert-base-uncased` on the same temporal split
   (`signalqueue.train_transformer --max-train 20000`). Transformers usually handle short
   or unusually worded narratives better than TF-IDF, at a much higher training and
   prediction cost.
2. Sentence embeddings for themes: replace TF-IDF + SVD by
   `sentence-transformers/all-MiniLM-L6-v2` embeddings before k-means.

Install the extra dependencies first:

```bash
uv sync --extra deep-learning
uv run python -m signalqueue.train_transformer --max-train 20000
```""",
        ),
        ("code", SETUP),
        (
            "code",
            """path = REPORTS / "transformer_results.json"
if path.exists():
    display(load("transformer_results.json"))
else:
    print("M5 not run in this repository snapshot (optional; needs the deep-learning extra).")""",
        ),
    ],
}


def build(execute: bool) -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        }
        nb.cells = [
            nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
            for kind, src in cells
        ]
        path = NB_DIR / f"{name}.ipynb"
        if execute:
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(NB_DIR)}}).execute()
        nbf.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    build(parser.parse_args().execute)
