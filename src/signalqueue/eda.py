"""Large-scale exploratory data analysis without loading the whole dataset into memory.

The Parquet dataset is scanned in record batches (pyarrow.dataset) and every statistic is
updated batch by batch:

- exact complaint count, complaints by product group, year-month, state, channel
- unique companies and ZIP codes with HyperLogLog (approximate, fixed memory) and an exact
  benchmark for companies
- duplicate narratives via hashing
- narrative availability over time and narrative length histogram / approximate quantiles
- company responses and timely-response rate by product group (Wilson CIs) and the
  product x response association (Cramer's V)
- heavy tail of complaints per company

With millions of rows almost every difference is "significant", so the report uses effect
sizes and confidence intervals instead of p-values. The same questions can be answered
directly on S3 with Athena; the SQL is in ATHENA_SQL.

    uv run python -m signalqueue.eda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

from signalqueue.config import load_config  # noqa: E402

ATHENA_SQL = {
    "count": "SELECT COUNT(*) FROM complaints",
    "approx_unique_companies": "SELECT approx_distinct(company) FROM complaints",
    "by_product_group": (
        "SELECT product_group, COUNT(*) AS n FROM complaints GROUP BY 1 ORDER BY n DESC"
    ),
    "monthly": (
        "SELECT date_trunc('month', date_received) AS month, COUNT(*) AS n, "
        "AVG(CAST(has_narrative AS integer)) AS narrative_share FROM complaints "
        "GROUP BY 1 ORDER BY 1"
    ),
    "response_by_product": (
        "SELECT product_group, company_response, COUNT(*) AS n FROM complaints GROUP BY 1, 2"
    ),
    "complaints_per_company": (
        "SELECT company, COUNT(*) AS n FROM complaints GROUP BY company ORDER BY n DESC LIMIT 50"
    ),
}


# ------------------------------------------------------------------------------ HyperLogLog
def hash64(value: str) -> int:
    """Stable 64-bit hash of a string (same value on every run and machine)."""
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "big")


class HyperLogLog:
    """HyperLogLog cardinality estimator with 2**p registers.

    Relative standard error is about 1.04 / sqrt(2**p) (0.8% for p = 14), using 2**p small
    registers instead of storing every distinct value.
    """

    def __init__(self, p: int = 14) -> None:
        if not 4 <= p <= 18:
            raise ValueError("p must be between 4 and 18")
        self.p = p
        self.m = 1 << p
        self.registers = np.zeros(self.m, dtype=np.uint8)
        self.alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(self.m, 0.7213 / (1 + 1.079 / self.m))

    def add(self, value: str) -> None:
        h = hash64(value)
        idx = h >> (64 - self.p)
        rest = (h << self.p) & ((1 << 64) - 1)
        rank = (64 - self.p) + 1 if rest == 0 else (64 - rest.bit_length()) + 1
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def update(self, values) -> None:
        for v in values:
            if v is not None:
                self.add(str(v))

    def merge(self, other: HyperLogLog) -> None:
        if other.p != self.p:
            raise ValueError("cannot merge sketches with different precision")
        np.maximum(self.registers, other.registers, out=self.registers)

    def estimate(self) -> float:
        raw = self.alpha * self.m**2 / float(np.sum(2.0 ** (-self.registers.astype(float))))
        zeros = int(np.count_nonzero(self.registers == 0))
        if raw <= 2.5 * self.m and zeros > 0:  # small-range correction (linear counting)
            return self.m * math.log(self.m / zeros)
        return raw

    @property
    def standard_error(self) -> float:
        return 1.04 / math.sqrt(self.m)


def benchmark_cardinality(values, p: int = 14) -> dict:
    """Exact distinct count (Python set) vs HyperLogLog: value, error, time and memory."""
    values = list(values)
    t0 = time.perf_counter()
    exact_set = set(values)
    t_exact = time.perf_counter() - t0
    t0 = time.perf_counter()
    hll = HyperLogLog(p)
    hll.update(values)
    est = hll.estimate()
    t_hll = time.perf_counter() - t0
    exact = len(exact_set)
    return {
        "n_values": len(values),
        "exact": exact,
        "hll_estimate": round(est),
        "relative_error": abs(est - exact) / exact if exact else 0.0,
        "hll_expected_se": hll.standard_error,
        "seconds_exact": t_exact,
        "seconds_hll": t_hll,
        "hll_memory_bytes": int(hll.registers.nbytes),
        "exact_set_memory_bytes_approx": int(sum(len(str(v)) + 49 for v in exact_set)),
    }


# --------------------------------------------------------------------------- effect sizes
def cramers_v(table: np.ndarray) -> float:
    """Cramer's V for an r x c contingency table (0 = no association, 1 = perfect)."""
    table = np.asarray(table, dtype=float)
    table = table[table.sum(1) > 0][:, table.sum(0) > 0]
    n = table.sum()
    if n == 0 or min(table.shape) < 2:
        return 0.0
    expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / n
    chi2 = float(((table - expected) ** 2 / expected).sum())
    return math.sqrt(chi2 / (n * (min(table.shape) - 1)))


def proportion_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Wilson confidence interval for a proportion: (estimate, low, high)."""
    if n == 0:
        return (float("nan"),) * 3
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return p, centre - half, centre + half


# ------------------------------------------------------------------------------ main scan
LENGTH_BINS = np.array([0, 25, 50, 100, 200, 400, 800, 1600, 3200, 10**9])
COLUMNS = [
    "complaint_id",
    "date_received",
    "product_group",
    "company",
    "state",
    "zip_code",
    "submitted_via",
    "company_response",
    "timely_response",
    "has_narrative",
    "narrative",
    "tags",
]


def run_eda(processed_path: str, batch_size: int = 200_000) -> dict:
    """Scan the Parquet dataset batch by batch and return all EDA statistics."""
    dataset = ds.dataset(processed_path, format="parquet", partitioning="hive")
    n = 0
    missing = Counter()
    by_group = Counter()
    by_month = Counter()
    narr_month = Counter()
    by_state = Counter()
    by_channel = Counter()
    by_tag = Counter()
    by_company = Counter()
    response = defaultdict(Counter)
    timely = defaultdict(lambda: [0, 0])
    length_hist = np.zeros(len(LENGTH_BINS) - 1, dtype=np.int64)
    narrative_hashes: Counter = Counter()
    hll_company, hll_zip = HyperLogLog(), HyperLogLog()

    for batch in dataset.to_batches(columns=COLUMNS, batch_size=batch_size):
        df = batch.to_pandas()
        n += len(df)
        for c in COLUMNS:
            missing[c] += int(df[c].isna().sum())
        df["product_group"] = df["product_group"].astype(str)
        by_group.update(df["product_group"].tolist())
        month = df["date_received"].astype("datetime64[ns]").dt.strftime("%Y-%m")
        by_month.update(month.tolist())
        narr_month.update(month[df["has_narrative"]].tolist())
        by_state.update(df["state"].fillna("NA").tolist())
        by_channel.update(df["submitted_via"].fillna("NA").tolist())
        by_tag.update(df["tags"].fillna("None").tolist())
        by_company.update(df["company"].tolist())
        for g, r in zip(df["product_group"], df["company_response"].fillna("NA"), strict=True):
            response[g][r] += 1
        known = df[df["timely_response"].notna()]
        for g, t in zip(known["product_group"], known["timely_response"], strict=True):
            timely[g][0] += int(t)
            timely[g][1] += 1
        text = df.loc[df["has_narrative"], "narrative"]
        length_hist += np.histogram(text.str.split().str.len().to_numpy(), bins=LENGTH_BINS)[0]
        narrative_hashes.update(hash64(t) for t in text)
        hll_company.update(df["company"].tolist())
        hll_zip.update(df["zip_code"].dropna().tolist())

    groups = sorted(response)
    responses = sorted({r for g in groups for r in response[g]})
    table = np.array([[response[g][r] for r in responses] for g in groups])
    n_narr = sum(narr_month.values())
    cum = np.cumsum(length_hist) / max(int(length_hist.sum()), 1)

    def approx_quantile(q: float) -> int:
        return int(LENGTH_BINS[1:][np.searchsorted(cum, q)])

    company_counts = np.array(sorted(by_company.values(), reverse=True))
    top10_share = float(company_counts[:10].sum() / n) if n else 0.0
    return {
        "n_complaints": n,
        "n_with_narrative": n_narr,
        "narrative_share": n_narr / n if n else 0.0,
        "unique_companies_hll": round(hll_company.estimate()),
        "unique_companies_exact": len(by_company),
        "unique_zip_codes_hll": round(hll_zip.estimate()),
        "hll_relative_standard_error": hll_company.standard_error,
        "duplicate_narratives": sum(c - 1 for c in narrative_hashes.values() if c > 1),
        "missing_proportion": {c: missing[c] / n for c in COLUMNS} if n else {},
        "by_product_group": dict(by_group.most_common()),
        "monthly": {
            m: {"n": by_month[m], "with_narrative": narr_month[m]} for m in sorted(by_month)
        },
        "top_states": dict(by_state.most_common(10)),
        "submitted_via": dict(by_channel.most_common()),
        "tags": dict(by_tag.most_common()),
        "top_companies": dict(by_company.most_common(15)),
        "top10_company_share": top10_share,
        "companies_with_1_complaint": int((company_counts == 1).sum()),
        "company_response_by_group": {g: dict(response[g]) for g in groups},
        "cramers_v_group_response": cramers_v(table),
        "timely_rate_by_group_ci95": {g: proportion_ci(*timely[g]) for g in sorted(timely)},
        "narrative_length_words": {
            "bins": LENGTH_BINS.tolist(),
            "counts": length_hist.tolist(),
            "approx_median_upper_bound": approx_quantile(0.5),
            "approx_p90_upper_bound": approx_quantile(0.9),
        },
    }


def make_figures(stats: dict, figures_dir: str) -> list[str]:
    """Product mix, monthly volume with narrative share, response mix, narrative length."""
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    blue, grey = "#2a6f97", "#9aa5b1"

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    g = stats["by_product_group"]
    names = list(g)[::-1]
    ax.barh(names, [g[k] / 1e6 for k in names], color=blue)
    ax.set_xlabel("complaints (millions)")
    ax.set_title("Complaints by product group")
    fig.tight_layout()
    paths.append(str(out / "complaints_by_product_group.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    months = list(stats["monthly"])
    if months:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.plot(
            months,
            [stats["monthly"][m]["n"] / 1e3 for m in months],
            color=blue,
            label="all complaints",
        )
        ax.plot(
            months,
            [stats["monthly"][m]["with_narrative"] / 1e3 for m in months],
            color=grey,
            label="with published narrative",
        )
        ax.set_ylabel("complaints per month (thousands)")
        step = max(1, len(months) // 10)
        ax.set_xticks(months[::step])
        ax.tick_params(axis="x", rotation=45)
        ax.legend(frameon=False)
        ax.set_title("Monthly complaint volume")
        fig.tight_layout()
        paths.append(str(out / "monthly_volume.png"))
        fig.savefig(paths[-1], dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    lens = stats["narrative_length_words"]
    labels = [f"<={b}" for b in lens["bins"][1:-1]] + [f">{lens['bins'][-2]}"]
    ax.bar(labels, lens["counts"], color=blue)
    ax.set_xlabel("narrative length (words)")
    ax.set_ylabel("complaints")
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Narrative length")
    fig.tight_layout()
    paths.append(str(out / "narrative_length.png"))
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Out-of-core EDA on the Parquet dataset")
    parser.add_argument("--processed-path", default=cfg["data"]["processed_path"])
    parser.add_argument("--out", default=str(Path(cfg["paths"]["reports"]) / "eda_summary.json"))
    parser.add_argument("--benchmark", action="store_true", help="exact vs HyperLogLog timing")
    args = parser.parse_args(argv)
    stats = run_eda(args.processed_path)
    if args.benchmark:
        companies = (
            ds.dataset(args.processed_path, format="parquet", partitioning="hive")
            .to_table(columns=["company"])
            .column(0)
            .to_pylist()
        )
        stats["cardinality_benchmark_company"] = benchmark_cardinality(companies)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stats, indent=2, default=str))
    make_figures(stats, cfg["paths"]["figures"])
    keys = ["n_complaints", "n_with_narrative", "unique_companies_hll", "unique_companies_exact"]
    print(json.dumps({k: stats[k] for k in keys}, indent=2))


if __name__ == "__main__":
    main()
