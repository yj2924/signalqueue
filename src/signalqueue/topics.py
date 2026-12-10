"""Complaint themes: topic clustering of narratives inside each product group.

A theme is one (product group, topic) pair. For each product group:

1. TF-IDF turns each cleaned narrative into a sparse vector of word and word-pair weights.
2. Truncated SVD (latent semantic analysis) compresses it to `svd_components` dense
   dimensions; rows are then L2-normalised, so the dot product of two rows is their cosine
   similarity.
3. k-means splits the group into `n_topics_per_group` topics (fewer for small groups).
4. Each topic is named by its top c-TF-IDF terms: the term frequencies of all narratives in
   one topic are pooled, and a term scores high when it is frequent in this topic and rare
   across topics:  w(t, c) = tf(t, c) * log(1 + A / f(t)), where tf(t, c) is the share of
   topic c's terms that are t, A is the average number of terms per topic and f(t) is the
   count of t over all topics.

The topic models are fitted on the 10% sample and then applied to every narrative complaint
by streaming the Parquet data, so the theme counts used for spike detection are complete.

Validation: CFPB `issue` is a weak label chosen by the consumer from a fixed menu. Within a
product group, normalised mutual information (NMI), adjusted Rand index (ARI) and purity
between topics and issues show whether topics carry information the menu also carries.
Perfect agreement is NOT the goal: a topic that cuts across issues (for example "agent
promised a refund that never came") is exactly what the menu cannot show.

    uv run python -m signalqueue.topics
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import normalize

from signalqueue.config import load_config
from signalqueue.eda import hash64
from signalqueue.preprocess import SEVERITY_PATTERNS, clean_narrative, severity_flags

# Words that appear in nearly every complaint and say nothing about the theme.
DOMAIN_STOP_WORDS = {
    "amount_token",
    "account",
    "accounts",
    "company",
    "consumer",
    "complaint",
    "bank",
    "credit",
    "card",
    "loan",
    "payment",
    "payments",
    "told",
    "called",
    "said",
    "did",
    "just",
    "time",
    "know",
    "like",
    "would",
    "also",
    "asked",
    "please",
    "received",
    "help",
    "need",
}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | DOMAIN_STOP_WORDS)

# Words that help clustering but are too generic to NAME a theme ("provide", "report"),
# skipped when the c-TF-IDF terms are chosen. Terms containing digits (for example statute
# numbers such as "1681") are skipped too.
NAME_STOP_WORDS = {
    "provide",
    "provided",
    "providing",
    "financial",
    "information",
    "report",
    "reports",
    "reporting",
    "reported",
    "year",
    "years",
    "despite",
    "date",
    "dates",
    "request",
    "requested",
    "requests",
    "opened",
    "open",
    "days",
    "day",
    "months",
    "month",
    "receive",
    "contacted",
    "contact",
    "stated",
    "state",
    "states",
    "documentation",
    "documents",
    "document",
    "issue",
    "issues",
    "multiple",
    "regarding",
    "respond",
    "response",
    "responded",
    "without",
    "since",
    "still",
    "even",
    "made",
    "make",
    "get",
    "got",
    "go",
    "going",
    "one",
    "want",
    "way",
    "never",
    "ve",
    "don",
    "able",
    "use",
    "used",
    "number",
    "letter",
    "letters",
    "sent",
    "send",
    "phone",
    "call",
    "calls",
    "email",
    "back",
    "new",
    "however",
    "per",
    "via",
    "pay",
    "paid",
    "money",
    "company",
    "companies",
    "agency",
}


def nameable(term: str) -> bool:
    """True if a term can be used in a theme name."""
    words = term.split()
    return not re.search(r"\d", term) and not all(w in NAME_STOP_WORDS for w in words)


ASSIGN_COLUMNS = [
    "complaint_id",
    "date_received",
    "product_group",
    "issue",
    "sub_issue",
    "company",
    "company_response",
    "timely_response",
    "narrative",
]


def n_topics_for(n_docs: int, max_topics: int) -> int:
    """Fewer topics for small groups: at most one topic per 500 narratives, at least 2."""
    return int(max(2, min(max_topics, n_docs // 500)))


def ctfidf_terms(
    texts: pd.Series, clusters: np.ndarray, vocabulary: dict, ngram_range, top_n: int
) -> dict[int, list[str]]:
    """Top c-TF-IDF terms of each cluster."""
    cv = CountVectorizer(vocabulary=vocabulary, ngram_range=ngram_range, stop_words=STOP_WORDS)
    counts = cv.transform(texts)
    k = int(clusters.max()) + 1
    pooled = np.vstack([np.asarray(counts[clusters == c].sum(axis=0)).ravel() for c in range(k)])
    tf = pooled / np.maximum(pooled.sum(axis=1, keepdims=True), 1)
    avg_terms = pooled.sum() / k
    idf = np.log(1 + avg_terms / np.maximum(pooled.sum(axis=0), 1))
    weights = tf * idf
    terms = np.array(cv.get_feature_names_out())
    weights[:, ~np.array([nameable(t) for t in terms])] = -np.inf
    return {c: terms[np.argsort(weights[c])[::-1][:top_n]].tolist() for c in range(k)}


def purity(clusters: np.ndarray, labels: pd.Series) -> float:
    """Share of documents whose cluster's most common label is their own label."""
    df = pd.DataFrame({"c": clusters, "y": labels.to_numpy()})
    return float(df.groupby("c")["y"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df))


class GroupTopicModel:
    """TF-IDF -> SVD -> normalise -> k-means for one product group."""

    def __init__(self, n_topics: int, svd_components: int, seed: int):
        self.vectorizer = TfidfVectorizer(
            max_features=50_000,
            min_df=5,
            max_df=0.9,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words=STOP_WORDS,
            dtype=np.float32,
        )
        self.svd_components = svd_components
        self.n_topics = n_topics
        self.seed = seed
        self.terms: dict[int, list[str]] = {}

    def embed(self, texts: pd.Series) -> np.ndarray:
        return normalize(self.svd.transform(self.vectorizer.transform(texts)))

    def fit(self, texts: pd.Series, top_terms: int) -> np.ndarray:
        x = self.vectorizer.fit_transform(texts)
        n_comp = min(self.svd_components, x.shape[1] - 1, x.shape[0] - 1)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
        z = normalize(self.svd.fit_transform(x))
        self.kmeans = KMeans(n_clusters=self.n_topics, n_init=4, random_state=self.seed)
        clusters = self.kmeans.fit_predict(z)
        self.terms = ctfidf_terms(
            texts, clusters, self.vectorizer.vocabulary_, self.vectorizer.ngram_range, top_terms
        )
        return clusters

    def assign(self, texts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Topic index and cosine similarity to the topic centroid for each narrative."""
        z = self.embed(texts)
        centroids = normalize(self.kmeans.cluster_centers_)
        sims = z @ centroids.T
        topic = sims.argmax(axis=1)
        return topic, sims[np.arange(len(topic)), topic]


def week_start(dates: pd.Series) -> pd.Series:
    """Monday of the week each date falls in."""
    d = pd.to_datetime(dates)
    return (d - pd.to_timedelta(d.dt.day_of_week, unit="D")).dt.normalize()


def theme_id(group: str, topic: int) -> str:
    return f"{group}:{int(topic):02d}"


def fit_topics(sample: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    """Fit one topic model per product group; return models and validation metrics."""
    t = cfg["topics"]
    seed = cfg["project"]["random_seed"]
    models, report = {}, {}
    for group, docs in sample.groupby("product_group", observed=True):
        if len(docs) < t.get("min_docs_per_group", 200):
            continue
        if len(docs) > t["max_docs_per_group"]:
            docs = docs.sample(t["max_docs_per_group"], random_state=seed)
        model = GroupTopicModel(
            n_topics_for(len(docs), t["n_topics_per_group"]), t["svd_components"], seed
        )
        clusters = model.fit(docs["text"], t["top_terms"])
        issue = docs["issue"].fillna("unknown")
        sizes = np.bincount(clusters, minlength=model.n_topics)
        report[group] = {
            "n_docs_fit": int(len(docs)),
            "n_topics": model.n_topics,
            "n_issues": int(issue.nunique()),
            "nmi_vs_issue": float(normalized_mutual_info_score(issue, clusters)),
            "ari_vs_issue": float(adjusted_rand_score(issue, clusters)),
            "purity_vs_issue": purity(clusters, issue),
            "baseline_purity_majority_issue": float(issue.value_counts(normalize=True).iloc[0]),
            "topics": {
                theme_id(group, c): {
                    "terms": model.terms[c],
                    "share_of_group": float(sizes[c] / len(docs)),
                    "top_issue": issue[clusters == c].value_counts().index[0],
                }
                for c in range(model.n_topics)
            },
        }
        models[group] = model
    return models, report


def theme_name(terms: list[str], n: int = 3) -> str:
    """Readable short name: first n c-TF-IDF terms that do not repeat a word already used."""
    picked, words = [], set()
    for term in terms:
        if set(term.split()) & words:
            continue
        picked.append(term)
        words |= set(term.split())
        if len(picked) == n:
            break
    return " / ".join(picked)


def assign_all(
    processed_path: str,
    models: dict,
    cfg: dict,
    out_dir: str | Path,
    evidence_from: str | None = None,
    evidence_per_week: int = 3,
    batch_size: int = 50_000,
) -> tuple[int, pd.DataFrame]:
    """Stream every narrative complaint and give it a theme, a similarity and severity flags.

    Assignments (without the narrative text) are written batch by batch as Parquet files
    into `out_dir`, so memory use does not grow with the number of complaints. Returns the
    number of rows written and the evidence candidates: the narratives closest to their theme
    centroid among complaints received on or after `evidence_from`, kept `evidence_per_week`
    per theme and week, so that any later lookback window can pick its own representative
    narratives.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part-*.parquet"):
        old.unlink()
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    start = pd.Timestamp(cfg["data"]["start_date"]).date()
    ev_from = pd.Timestamp(evidence_from).date() if evidence_from else None
    evidence, n_rows, part = pd.DataFrame(), 0, 0
    for group, model in models.items():
        flt = (
            (pc.field("has_narrative") == True)  # noqa: E712
            & (pc.field("product_group") == group)
            & (pc.field("date_received") >= start)
        )
        for batch in dataset.to_batches(columns=ASSIGN_COLUMNS, filter=flt, batch_size=batch_size):
            df = batch.to_pandas()
            df["product_group"] = group
            text = df["narrative"].map(clean_narrative)
            keep = text.str.len() > 0
            df, text = df[keep], text[keep]
            if df.empty:
                continue
            topic, sim = model.assign(text)
            df["theme"] = [theme_id(group, t) for t in topic]
            # fingerprint of the cleaned text: identical narratives (template letters,
            # coordinated campaigns) share it
            df["text_hash"] = np.array([hash64(t) for t in text], dtype=np.uint64).astype(np.int64)
            df["similarity"] = sim.astype(np.float32)
            flags = pd.DataFrame([severity_flags(s) for s in df["narrative"]], index=df.index)
            df = pd.concat([df, flags], axis=1)
            df["severe"] = flags.any(axis=1)
            df["date_received"] = pd.to_datetime(df["date_received"])
            if ev_from is not None:
                recent = df[df["date_received"] >= pd.Timestamp(ev_from)].copy()
                if len(recent):
                    recent["week"] = week_start(recent["date_received"])
                    evidence = (
                        pd.concat([evidence, recent])
                        .sort_values("similarity", ascending=False)
                        .groupby(["theme", "week"])
                        .head(evidence_per_week)
                    )
            df.drop(columns=["narrative"]).to_parquet(
                out_dir / f"part-{part:05d}.parquet", index=False
            )
            n_rows += len(df)
            part += 1
    return n_rows, evidence.reset_index(drop=True)


def read_assignments(
    path: str | Path, columns: list[str] | None = None, start=None, end=None
) -> pd.DataFrame:
    """Read theme assignments, optionally only some columns and a date range (inclusive)."""
    dataset = ds.dataset(str(path), format="parquet")
    flt = None
    if start is not None:
        flt = pc.field("date_received") >= pd.Timestamp(start)
    if end is not None:
        cond = pc.field("date_received") <= pd.Timestamp(end)
        flt = cond if flt is None else flt & cond
    df = dataset.to_table(columns=columns, filter=flt).to_pandas()
    for col in ["product_group", "theme", "company", "issue", "sub_issue", "company_response"]:
        if col in df:
            df[col] = df[col].astype("category")
    return df


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Fit topic models and assign themes")
    parser.add_argument("--sample", default=cfg["data"]["sample_path"])
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    parser.add_argument(
        "--evidence-from",
        default=None,
        help="keep evidence narratives received on/after this date "
        "(default: lookback window before the last data week)",
    )
    args = parser.parse_args(argv)

    sample = pd.read_parquet(args.sample)
    models, report = fit_topics(sample, cfg)
    for group_report in report.values():
        for topic in group_report["topics"].values():
            topic["name"] = theme_name(topic["terms"])
    models_dir = Path(cfg["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, models_dir / "topics.joblib")

    # Evidence candidates come from the last year of narrative data; the priority step
    # later picks the ones inside its own lookback window.
    evidence_from = args.evidence_from or str(
        (pd.Timestamp(sample["date_received"].max()) - pd.Timedelta(weeks=52)).date()
    )
    out_dir = Path(cfg["data"]["processed_path"]).parent
    n_rows, evidence = assign_all(
        args.processed_path, models, cfg, out_dir / "theme_assignments", evidence_from
    )
    evidence.to_parquet(out_dir / "theme_evidence.parquet", index=False)
    severe = read_assignments(out_dir / "theme_assignments", ["severe"])["severe"]

    summary = {
        "n_assigned": int(n_rows),
        "n_themes": int(sum(r["n_topics"] for r in report.values())),
        "severity_patterns": SEVERITY_PATTERNS,
        "severe_share": float(severe.mean()),
        "groups": report,
    }
    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "topics.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {
                g: {
                    k: round(v, 3) if isinstance(v, float) else v
                    for k, v in r.items()
                    if k != "topics"
                }
                for g, r in report.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    # Run main() from the imported module so that pickled GroupTopicModel objects refer to
    # signalqueue.topics (loadable anywhere) instead of __main__.
    from signalqueue import topics

    topics.main()
