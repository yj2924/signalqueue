"""Spike detection on weekly theme counts, and a backtest of the detector.

For theme k and week t, let x_{k,t} be the number of complaints. The baseline is the
previous `baseline_weeks` weeks x_{k,t-B}, ..., x_{k,t-1}. With m = median of the baseline
and MAD = median(|x - m|) over the baseline,

    z_{k,t} = (x_{k,t} - m) / s,   s = max(1.4826 * MAD, sqrt(max(m, 1)))

1.4826 * MAD estimates the standard deviation when counts are roughly normal, and median /
MAD are not pulled up by earlier spikes the way a mean / standard deviation would be. The
floor sqrt(m) is the standard deviation of a Poisson count with mean m: when the baseline
is flat (MAD = 0), ordinary random variation still exists and must not count as a spike.

A week is a spike when z >= z_threshold AND x >= min_weekly_count (tiny themes excluded).

Data end: the CFPB stopped publishing narratives in August 2026 and had already published
fewer and fewer from late 2025, so the last weeks are not comparable with earlier weeks.
`resolve_as_of` picks the last week whose total narrative count is at least half the median
of the 26 weeks before it, and all analysis ends there.

Backtest: copy a real weekly series, add an artificial jump of (lift - 1) * m complaints in
one random week, and check whether the detector fires there (detection rate). The false
alarm rate is the share of real theme-weeks flagged in the untouched data; it is an upper
bound, because some of those flags are real events. `threshold_sensitivity` repeats the
backtest for several thresholds.

    uv run python -m signalqueue.spikes
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from signalqueue.config import load_config
from signalqueue.topics import read_assignments, week_start


def weekly_counts(assignments: pd.DataFrame) -> pd.DataFrame:
    """Theme x week matrix of complaint counts; weeks with no complaints are 0."""
    weeks = week_start(assignments["date_received"])
    table = pd.crosstab(assignments["theme"].astype(str), weeks)
    full = pd.date_range(table.columns.min(), table.columns.max(), freq="7D")
    return table.reindex(columns=full, fill_value=0)


def resolve_as_of(weekly: pd.DataFrame, ratio: float = 0.5, window: int = 26) -> pd.Timestamp:
    """Last week before total volume first falls under `ratio` x its trailing median."""
    total = weekly.sum(axis=0)
    trailing = total.shift(1).rolling(window, min_periods=window).median()
    broken = total < ratio * trailing
    if broken.any():
        first = broken.idxmax()
        return total.index[total.index.get_loc(first) - 1]
    return total.index[-1]


def robust_z(weekly: pd.DataFrame, baseline_weeks: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Robust z score of every theme-week against the previous `baseline_weeks` weeks."""
    x = weekly.to_numpy(dtype=float)
    n_themes, n_weeks = x.shape
    z = np.full_like(x, np.nan)
    med = np.full_like(x, np.nan)
    for t in range(baseline_weeks, n_weeks):
        base = x[:, t - baseline_weeks : t]
        m = np.median(base, axis=1)
        mad = np.median(np.abs(base - m[:, None]), axis=1)
        s = np.maximum(1.4826 * mad, np.sqrt(np.maximum(m, 1)))
        z[:, t] = (x[:, t] - m) / s
        med[:, t] = m
    return (
        pd.DataFrame(z, index=weekly.index, columns=weekly.columns),
        pd.DataFrame(med, index=weekly.index, columns=weekly.columns),
    )


def detect_spikes(weekly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per spike: theme, week, count, baseline median, z."""
    s = cfg["spikes"]
    z, med = robust_z(weekly, s["baseline_weeks"])
    hit = (z >= s["z_threshold"]) & (weekly >= s["min_weekly_count"])
    rows = []
    for i, j in zip(*np.where(hit.to_numpy()), strict=True):
        theme, week = weekly.index[i], weekly.columns[j]
        rows.append(
            {
                "theme": theme,
                "week": week,
                "count": int(weekly.iat[i, j]),
                "baseline_median": float(med.iat[i, j]),
                "z": float(z.iat[i, j]),
            }
        )
    return pd.DataFrame(rows, columns=["theme", "week", "count", "baseline_median", "z"])


def backtest(
    weekly: pd.DataFrame, cfg: dict, lifts=(1.5, 2.0, 3.0), n_trials: int = 500, seed: int = 42
) -> dict:
    """Detection rate of injected jumps and false alarm rate on the real data."""
    s = cfg["spikes"]
    b = s["baseline_weeks"]
    rng = np.random.default_rng(seed)
    z, med = robust_z(weekly, b)
    real_hits = (z >= s["z_threshold"]) & (weekly >= s["min_weekly_count"])
    eligible = (med >= s["min_weekly_count"]).to_numpy().copy()
    eligible[:, :b] = False
    cand = np.argwhere(eligible)
    out = {
        "theme_weeks_tested": int(eligible.sum()),
        "alert_rate": float(real_hits.to_numpy()[eligible].mean()),
        "detection_rate": {},
    }
    x = weekly.to_numpy(dtype=float)
    for lift in lifts:
        detected = 0
        picks = cand[rng.integers(0, len(cand), n_trials)]
        for i, t in picks:
            base = x[i, t - b : t]
            m = np.median(base)
            mad = np.median(np.abs(base - m))
            sd = max(1.4826 * mad, np.sqrt(max(m, 1)))
            injected = x[i, t] + (lift - 1) * m
            fired = (injected - m) / sd >= s["z_threshold"]
            detected += int(fired and injected >= s["min_weekly_count"])
        out["detection_rate"][f"{lift:g}x_baseline"] = detected / n_trials
    return out


def threshold_sensitivity(
    weekly: pd.DataFrame, cfg: dict, thresholds=(2.5, 3.0, 3.5, 4.0), seed: int = 42
) -> list[dict]:
    """Backtest at several z thresholds: the trade-off between detection and alert volume."""
    rows = []
    for thr in thresholds:
        c = {**cfg, "spikes": {**cfg["spikes"], "z_threshold": thr}}
        bt = backtest(weekly, c, seed=seed)
        rows.append({"z_threshold": thr, "alert_rate": bt["alert_rate"], **bt["detection_rate"]})
    return rows


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Weekly theme spikes and detector backtest")
    parser.add_argument(
        "--assignments",
        default=str(Path(cfg["data"]["processed_path"]).parent / "theme_assignments"),
    )
    args = parser.parse_args(argv)

    assignments = read_assignments(args.assignments, ["theme", "date_received"])
    weekly = weekly_counts(assignments)
    as_of = resolve_as_of(weekly)
    weekly = weekly.loc[:, weekly.columns <= as_of]
    spikes = detect_spikes(weekly, cfg)

    out_dir = Path(cfg["data"]["processed_path"]).parent
    weekly.columns = weekly.columns.strftime("%Y-%m-%d")
    weekly.to_parquet(out_dir / "theme_weekly.parquet")
    reports = Path(cfg["paths"]["reports"])
    spikes.sort_values("z", ascending=False).to_csv(reports / "spikes.csv", index=False)
    weekly.columns = pd.to_datetime(weekly.columns)
    result = {
        "as_of_week": str(as_of.date()),
        "n_themes": int(weekly.shape[0]),
        "n_weeks": int(weekly.shape[1]),
        "n_spikes": int(len(spikes)),
        "spikes_last_4_weeks": int((spikes["week"] > as_of - pd.Timedelta(weeks=4)).sum()),
        "backtest": backtest(weekly, cfg, seed=cfg["project"]["random_seed"]),
        "threshold_sensitivity": threshold_sensitivity(
            weekly, cfg, seed=cfg["project"]["random_seed"]
        ),
    }
    (reports / "spikes.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
