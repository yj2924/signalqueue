"""Priority score and action queue for complaint themes.

For each theme, inside the lookback window (the `lookback_weeks` weeks ending at the
as-of week chosen in spikes.py):

1. volume   = log(1 + n), n = complaints in the window.
2. growth   = the largest robust z score (see spikes.py) in the last 4 weeks of the window.
3. severity = share of the theme's narratives that mention fraud / identity theft, money
              lost, a frozen account or blocked funds, or foreclosure / repossession /
              wage garnishment (preprocess.SEVERITY_PATTERNS).
4. response = 0.5 * share answered late + 0.5 * share closed without any relief, i.e. the
              company's answer did not fix anything for the consumer.

The four raw measures have different units, so each is turned into a percentile rank
r in (0, 1] among the eligible themes (a rank says "higher than this share of themes"),
and the score is

    priority = 100 * (w_volume * r_volume + w_growth * r_growth
                      + w_severity * r_severity + w_response * r_response)

with weights from configs/config.yaml (they sum to 1, so the score is between 0 and 100).

Constraints and flags: themes with fewer than `min_complaints` complaints in the window are
not ranked (too little evidence); a theme where one company has more than
`company_concentration_flag` of the complaints is flagged, because it is probably one firm's
problem rather than a market-wide product gap; a theme where more than `template_flag` of the
narratives are texts repeated 3+ times in the window is flagged as templated (form letters or
a coordinated campaign), so its volume overstates the number of independent experiences.

    uv run python -m signalqueue.priority
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from signalqueue.config import load_config
from signalqueue.preprocess import SEVERITY_PATTERNS
from signalqueue.spikes import robust_z
from signalqueue.topics import read_assignments

SEVERITY_COLUMNS = list(SEVERITY_PATTERNS)
TEMPLATE_MIN_REPEATS = 3
NO_RELIEF = {"Closed with explanation", "Closed", "Closed without relief", "Untimely response"}
OWNER_BY_SEVERITY = {
    "fraud_or_identity_theft": "Risk & fraud operations",
    "money_lost": "Payments operations & CX",
    "account_frozen": "Payments operations & CX",
    "home_or_wage_loss": "Servicing & collections policy",
}


def window_bounds(as_of: pd.Timestamp, lookback_weeks: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First day and last day (inclusive) of the lookback window ending with week `as_of`."""
    start = as_of - pd.Timedelta(weeks=lookback_weeks - 1)
    return start, as_of + pd.Timedelta(days=6)


def theme_stats(
    assignments: pd.DataFrame, weekly: pd.DataFrame, as_of: pd.Timestamp, cfg: dict
) -> pd.DataFrame:
    """Raw measures for every theme in the lookback window."""
    p = cfg["priority"]
    start, end = window_bounds(as_of, p["lookback_weeks"])
    win = assignments[
        (assignments["date_received"] >= start) & (assignments["date_received"] <= end)
    ].copy()
    win["theme"] = win["theme"].astype(str)
    win["untimely"] = ~win["timely_response"].fillna(True).astype(bool)
    closed = win["company_response"].astype(str) != "In progress"
    win["no_relief"] = win["company_response"].astype(str).isin(NO_RELIEF) & closed

    if "text_hash" in win:  # same text 3+ times in the window: template letter / campaign
        repeats = win.groupby("text_hash")["text_hash"].transform("size")
        win["templated"] = repeats >= TEMPLATE_MIN_REPEATS
    else:
        win["templated"] = False
    g = win.groupby("theme", observed=True)
    stats = pd.DataFrame(
        {
            "product_group": g["product_group"].first().astype(str),
            "n": g.size(),
            "severity_share": g["severe"].mean(),
            "untimely_share": g["untimely"].mean(),
            "no_relief_share": g["no_relief"].mean(),
            "n_companies": g["company"].nunique(),
            "template_share": g["templated"].mean(),
        }
    )
    for col in SEVERITY_COLUMNS:
        stats[f"share_{col}"] = g[col].mean()
    company_counts = win.groupby(["theme", "company"], observed=True).size()
    top = company_counts.sort_values(ascending=False).groupby(level=0).head(1)
    top = top.reset_index(level=1)
    stats["top_company"] = top["company"].astype(str)
    stats["top_company_share"] = top[0] / stats["n"]
    stats["response_gap"] = 0.5 * stats["untimely_share"] + 0.5 * stats["no_relief_share"]

    z, _ = robust_z(weekly, cfg["spikes"]["baseline_weeks"])
    recent = [w for w in weekly.columns if as_of - pd.Timedelta(weeks=3) <= w <= as_of]
    stats["growth_z"] = z[recent].max(axis=1).reindex(stats.index)
    last4 = weekly[recent].sum(axis=1)
    prev = [w for w in weekly.columns if start <= w < recent[0]]
    prev_rate = weekly[prev].sum(axis=1) / max(len(prev), 1)
    stats["growth_pct_last4_vs_prev"] = (last4 / 4 / prev_rate.replace(0, np.nan) - 1).reindex(
        stats.index
    )
    stats["spiking"] = stats["growth_z"] >= cfg["spikes"]["z_threshold"]
    return stats


def score(stats: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Percentile-rank the measures among eligible themes and combine them with weights."""
    p = cfg["priority"]
    w = p["weights"]
    out = stats.copy()
    out["eligible"] = out["n"] >= p["min_complaints"]
    out["concentrated"] = out["top_company_share"] > p["company_concentration_flag"]
    out["templated"] = out.get("template_share", 0) > p.get("template_flag", 0.5)
    el = out["eligible"]
    out.loc[el, "r_volume"] = np.log1p(out.loc[el, "n"]).rank(pct=True)
    out.loc[el, "r_growth"] = out.loc[el, "growth_z"].fillna(0).rank(pct=True)
    out.loc[el, "r_severity"] = out.loc[el, "severity_share"].rank(pct=True)
    out.loc[el, "r_response"] = out.loc[el, "response_gap"].rank(pct=True)
    for k in ["volume", "growth", "severity", "response"]:
        out[f"points_{k}"] = 100 * w[k] * out[f"r_{k}"]
    out["priority"] = out[
        [f"points_{k}" for k in ["volume", "growth", "severity", "response"]]
    ].sum(axis=1, min_count=4)
    out = out.sort_values(["eligible", "priority"], ascending=[False, False])
    out["rank"] = np.where(out["eligible"], np.arange(1, len(out) + 1), np.nan)
    q75 = out.loc[el, "priority"].quantile(0.75)
    out["action"] = np.select(
        [~out["eligible"], out["spiking"], out["priority"] >= q75],
        ["not ranked (too few complaints)", "investigate now", "roadmap candidate"],
        default="monitor",
    )
    out["owner"] = out.apply(_owner, axis=1)
    return out


def _owner(row: pd.Series) -> str:
    """Team that should take the item: by the theme's most common severity category."""
    shares = {c: row[f"share_{c}"] for c in SEVERITY_COLUMNS}
    top, share = max(shares.items(), key=lambda kv: kv[1])
    return OWNER_BY_SEVERITY[top] if share >= 0.10 else "Product & CX"


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Score themes and build the action queue")
    parser.parse_args(argv)
    processed = Path(cfg["data"]["processed_path"]).parent
    reports = Path(cfg["paths"]["reports"])
    spikes = json.loads((reports / "spikes.json").read_text())
    as_of = pd.Timestamp(spikes["as_of_week"])
    weekly = pd.read_parquet(processed / "theme_weekly.parquet")
    weekly.columns = pd.to_datetime(weekly.columns)
    start, end = window_bounds(as_of, cfg["priority"]["lookback_weeks"])
    assignments = read_assignments(processed / "theme_assignments", start=start, end=end)

    scored = score(theme_stats(assignments, weekly, as_of, cfg), cfg)
    scored.to_csv(reports / "priority_scores.csv", index_label="theme")
    summary = {
        "window": [str(start.date()), str(end.date())],
        "themes_in_window": int(len(scored)),
        "themes_ranked": int(scored["eligible"].sum()),
        "actions": scored["action"].value_counts().to_dict(),
        "concentrated_themes": int((scored["eligible"] & scored["concentrated"]).sum()),
        "templated_themes": int((scored["eligible"] & scored["templated"]).sum()),
        "top10": scored.head(10)[["product_group", "n", "priority", "action", "owner"]]
        .round(1)
        .reset_index()
        .to_dict("records"),
    }
    (reports / "priority_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
