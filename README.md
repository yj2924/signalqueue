# SignalQueue

[![Python CI](https://github.com/yj2924/signalqueue/actions/workflows/ci.yml/badge.svg)](https://github.com/yj2924/signalqueue/actions/workflows/ci.yml)

**From consumer complaints to a ranked product action queue.** SignalQueue reads the free-text
narratives of CFPB consumer complaints, groups them into themes, detects themes that are
spiking, scores each theme on volume, growth, severity and company response, and produces an
action queue with an evidence card per theme for fintech product, CX and risk teams.

The product framing (users, pain points, success metrics, non-goals, decision log) is in
[docs/PRD.md](docs/PRD.md). The latest action queue is in
[reports/action_queue.md](reports/action_queue.md).

Course project for STAT GR5293 (Columbia, Fall 2026), built step by step on the ML pipeline
of Lectures 22-23: uv environment, S3-ready ingestion, Parquet, out-of-core EDA and
sampling, classical and transformer models, MLflow, pytest, Ruff, GitHub Actions.

## 1. Data

1. Source: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/),
   a U.S. government work in the public domain.
2. The CFPB stopped publishing complaint narratives in August 2026, and the current
   `complaints.csv.zip` no longer has a narrative column. Narratives remain available in the
   FOIA [Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
   This project uses archive exports 3-21: complaints received May 2021 - August 2026,
   about 1.1 GB zipped.
3. After validation: 15,460,423 complaints (no row rejected), 3,119,981 with a narrative
   (20.2%), 6,278 companies. Credit reporting is 87% of all complaints; the three national
   credit bureaus alone receive 84%.
4. 1,186,962 narratives (38%) are exact copies of another narrative: template dispute
   letters and coordinated campaigns. SignalQueue flags themes dominated by repeated text.

## 2. Results

All numbers below are produced by `make pipeline` and stored in `reports/`.

### 2.1 Routing classifier (narrative -> product group, 9 classes)

Hash sample of 10% of narrative complaints (311,327), temporal split: train May 2021 - June
2024 (131,765), validation July 2024 - June 2025 (115,103), test July 2025 - July 2026
(64,459). Test macro-F1 with a 95% interval from a bootstrap over companies:

1. M0 majority class: 0.085 (accuracy 0.620, the share of credit reporting).
2. M1 Multinomial Naive Bayes, TF-IDF: 0.648 [0.602, 0.671].
3. M2 logistic regression, TF-IDF word 1-2 grams, class-balanced: 0.748 [0.700, 0.769];
   0.20 ms per complaint.
4. M3 hashing trick + SGD (log loss): 0.752 [0.712, 0.769]; 0.14 ms per complaint. Because it
   needs no vocabulary, it can also be trained out of core: `signalqueue.train_online`
   streams all 1,318,528 training narratives (2 epochs, `partial_fit`, constant memory) and
   reaches validation macro-F1 0.707 on all 1,152,554 validation narratives. It is a little
   below the sample model (0.743) because a pure stream has no IDF weighting; batches must
   mix all product groups, otherwise SGD forgets earlier classes (see the docstring).
5. M4 TF-IDF + SVD (200 dims) + LightGBM: 0.629 [0.585, 0.646]. Compressing 100,000 sparse
   features to 200 dense ones loses the specific words that identify a product.
6. M5 DistilBERT: optional (notebook 04), not run here (no GPU).

Logistic regression per-class test F1: credit reporting 0.92, mortgage 0.88, student loan
0.79, bank account 0.77, vehicle loan 0.73, debt collection 0.72, credit card 0.70, payments
0.68, personal loan 0.56. The learning curve flattens after about 65,000 training narratives
(validation macro-F1 0.715 at 50% of the data vs 0.717 at 100%), so more data of the same
kind would not help much; the remaining errors are between overlapping products (a debt
collector reporting to a credit bureau; a card used in a payment app).

### 2.2 Themes

92 themes (TF-IDF, SVD 100, k-means, at most 12 per product group; fewer for small groups),
fitted on the sample and assigned to all 3.1 million narratives. Against the CFPB `issue`
field as a weak label, purity is at or above the majority-issue baseline in every group (for
example payments 0.57 vs 0.46, mortgage 0.65 vs 0.52) while NMI stays low (0.10-0.27): themes
carry issue information but also cut across the issue menu, which is the point.

### 2.3 Spike detection

Weekly theme counts, robust z against the previous 12 weeks, threshold 3.5. Backtest by
injecting jumps into the real series (15,847 eligible theme-weeks):

1. Detection rate: 98% for a jump to 3x the baseline median, 70% for 2x, 30% for 1.5x.
2. Alert rate on the untouched data: 3.0% of theme-weeks, about 3 alerts a week across 92
   themes (an upper bound on false alarms, since it includes real events).
3. Threshold trade-off: z >= 2.5 detects 84% of 2x jumps but alerts on 6.4% of theme-weeks;
   z >= 4.0 detects 62% at 2.3%. 3.5 keeps the weekly alert list short enough to review.
4. The largest spike in five years is the week of 13 January 2025: 17,393 payments
   narratives in one theme that barely existed before, almost all near-identical letters
   about Cash App and Zelle fraud handling. It followed the CFPB's lawsuit over Zelle fraud
   (20 December 2024) and its order against Cash App's operator Block (16 January 2025).
   The detector finds it; the repeated-text flag explains it.

### 2.4 Action queue

Analysis window 15 September - 7 December 2025: narrative publication fell sharply after
that, so `resolve_as_of` ends the analysis at the last complete week. 90 of 92 themes had at
least 30 complaints and were ranked.

Actions: 8 themes "investigate now" (spiking in the last 4 weeks), 18 "roadmap candidate"
(top quarter of scores), 64 "monitor". 17 ranked themes are concentrated in one company and
15 are mostly repeated template text; both are flagged on the cards, not hidden.

Top five (full list and evidence cards in [reports/action_queue.md](reports/action_queue.md)):

1. **Payments: unauthorized transactions and missing funds** (`payments:02`), score 82.6,
   investigate now. 1,158 complaints, up 32% in the last 4 weeks (robust z 4.9); 52% mention
   fraud or unauthorized use, 16% a frozen account. Spread across Cash App's operator Block
   (21%), PayPal (14%) and banks, so a market-wide P2P problem.
2. **Bank accounts: access to funds** (`bank_account:03`), score 79.6, roadmap candidate.
   1,605 complaints; 21% frozen or closed accounts, 45% fraud terms.
3. **Vehicle loans: contract disputes and repossession** (`vehicle_loan:02`), score 78.3,
   investigate now. Up 53% (z 5.5); 38% mention repossession, foreclosure or garnishment.
4. **Bank accounts: transaction disputes and claims** (`bank_account:00`), score 74.7;
   62% fraud terms.
5. **Mortgage servicing and foreclosure** (`mortgage:07`), score 73.9; 35% mention loss-of-home terms such as
   foreclosure; one servicer has 21% of the complaints.

![Action queue](reports/figures/action_queue_scores.png)

![Top theme weekly](reports/figures/top_theme_weekly.png)

## 3. Pipeline

```text
CFPB archive (.zip)  ->  ingest + validate  ->  Parquet (partitioned by product group)
   (local or S3)            quarantine.csv           |
                                                     +-> EDA (streaming, HyperLogLog)
                                                     +-> 10% hash sample -> M0-M5 -> evaluate
                                                     +-> themes -> weekly counts -> spikes
                                                                   -> priority -> evidence cards
```

1. `ingest.py`: reads every export in chunks (local folder or `s3://` prefix), applies five
   validation rules (bad id, bad date, missing product, missing company, duplicate id across
   all files), writes Parquet partitioned by product group and a quarantine file.
2. `eda.py`: batch statistics over Parquet; HyperLogLog distinct counts benchmarked against
   exact counts; Cramér's V; Wilson intervals; Athena SQL equivalents.
3. `sample.py`: deterministic hash sample on `complaint_id`; temporal or company split.
4. `train.py`, `train_online.py`, `train_transformer.py`, `evaluate.py`, `predict.py`:
   models M0-M5 tracked in MLflow; macro-F1, company bootstrap, confusion matrix, learning
   curve; command-line prediction with severity flags.
5. `topics.py`, `spikes.py`, `priority.py`, `cards.py`: the product layer.

## 4. How to run

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12 or 3.13, about 6 GB free disk.
On macOS, LightGBM needs OpenMP: `brew install libomp`.

```bash
git clone https://github.com/yj2924/signalqueue.git
cd signalqueue
uv sync --locked                  # environment from uv.lock
make download                     # CFPB archive exports 3-21 into data/raw/
make pipeline                     # ingest -> EDA -> sample -> models -> queue -> tests
```

Single steps: `make ingest`, `make eda`, `make sample`, `make train`, `make evaluate`,
`make queue` (themes, spikes, priority, cards). Experiment tracking: `make mlflow`, then
open http://127.0.0.1:5000.

Data on S3: `S3_URI=s3://YOUR-BUCKET/cfpb/raw/ make download` copies the exports to the
bucket; set `data.raw_path` in `configs/config.yaml` to that prefix and ingestion reads from
S3 (boto3 credentials from the usual AWS environment). The same Parquet layout can be
queried with Athena (`eda.ATHENA_SQL`).

Route a new complaint:

```bash
uv run python -m signalqueue.predict "Cash App froze my account and never returned my funds."
```

## 5. Tests and CI

1. `tests/unit`: preprocessing, data validation rules, HyperLogLog and statistics,
   sampling and splits, topic model, spike detector and backtest, priority score.
2. `tests/integration`: the whole pipeline end to end on a fixture of 540 real CFPB rows
   (three periods, all product groups, five deliberately broken rows), and ingestion from S3
   mocked with moto.
3. `make test`, `make lint`. GitHub Actions runs Ruff and pytest on Ubuntu and macOS with
   Python 3.12 and 3.13, and uploads coverage.

## 6. Project structure

```text
signalqueue/
├── .github/workflows/ci.yml
├── configs/config.yaml
├── data/{raw,processed,samples}/      (not in Git)
├── docs/PRD.md
├── notebooks/
│   ├── 01_data_quality.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_statistical_models.ipynb
│   └── 04_transformer_models.ipynb
├── src/signalqueue/
│   ├── __init__.py  config.py  ingest.py  preprocess.py  eda.py  sample.py
│   ├── train.py  train_online.py  train_transformer.py  evaluate.py  predict.py
│   └── topics.py  spikes.py  priority.py  cards.py
├── tests/{unit,integration,fixtures}/
├── scripts/{download_data.sh,run_pipeline.sh,build_notebooks.py}
├── reports/  (JSON, CSV, Markdown results)   reports/figures/
├── models/                                (not in Git)
├── .gitignore  .python-version  Makefile  pyproject.toml  uv.lock
└── README.md
```

## 7. Limitations

1. Narratives exist only when the consumer consents to publication (about 20% of complaints
   here) and are redacted by the CFPB; consenting consumers may differ from the rest.
2. Publication lag and the end of publication: complaints appear after the company responds
   (or after 15 days), narratives after further review; narrative publication fell from late
   2025 and stopped in August 2026. The queue therefore describes autumn 2025, not today.
3. Complaints are not a representative sample of all customers or all problems: they come
   from people who know the CFPB portal, counts scale with company size, and template letters
   and campaigns inflate some themes. Nothing here is a rate per customer or a ranking of
   companies.
4. A complaint is an allegation; the CFPB does not verify narratives.
5. Severity flags are keyword rules; they can miss paraphrases and over-count quoted words
   (for example "fraud" in a template dispute letter).
6. Topic names are automatic c-TF-IDF terms; a human should rename a theme before it goes on
   a roadmap.

## 8. Next steps

1. Count near-duplicate narratives once (MinHash) in volume and growth, not only flag them.
2. Sentence-embedding themes and DistilBERT routing (notebook 04) on a GPU.
3. Interrupted time series around dated enforcement actions.
4. The same pipeline on a company's own support tickets or app reviews, where consent and
   lag are not limits.

## License and data use

Code: MIT. Data: CFPB Consumer Complaint Database, public domain; the committed fixture in
`tests/fixtures/` contains 540 published, CFPB-redacted complaints.
