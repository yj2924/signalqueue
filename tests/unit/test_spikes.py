import numpy as np
import pandas as pd
import pytest

from signalqueue.spikes import backtest, detect_spikes, resolve_as_of, robust_z, weekly_counts

CFG = {"spikes": {"baseline_weeks": 12, "z_threshold": 3.5, "min_weekly_count": 10}}


def weekly_frame(rows: dict[str, list[int]]) -> pd.DataFrame:
    n = len(next(iter(rows.values())))
    weeks = pd.date_range("2024-01-01", periods=n, freq="7D")
    return pd.DataFrame(rows, index=weeks).T


def test_robust_z_flags_jump_but_not_noise():
    rng = np.random.default_rng(0)
    base = rng.poisson(100, 30).tolist()
    jump = base.copy()
    jump[25] = 220
    z, med = robust_z(weekly_frame({"a": base, "b": jump}), 12)
    assert z.loc["b"].iloc[25] > 3.5
    assert (z.loc["a"].iloc[12:].abs() < 3.5).all()
    assert z.iloc[:, :12].isna().all().all()  # no baseline yet
    assert med.loc["a"].iloc[20] == pytest.approx(np.median(base[8:20]))


def test_poisson_floor_when_baseline_is_flat():
    # MAD = 0; without the floor any +1 would be an infinite z score
    z, _ = robust_z(weekly_frame({"flat": [25] * 12 + [30]}), 12)
    assert z.loc["flat"].iloc[12] == pytest.approx(5 / 5)


def test_detect_spikes_respects_min_count():
    w = weekly_frame({"small": [1] * 12 + [9], "big": [40] * 12 + [90]})
    spikes = detect_spikes(w, CFG)
    assert spikes["theme"].tolist() == ["big"]
    assert spikes.iloc[0]["count"] == 90


def test_weekly_counts_fills_missing_weeks_with_zero():
    a = pd.DataFrame(
        {
            "theme": ["x", "x", "y"],
            "date_received": pd.to_datetime(["2024-01-01", "2024-01-17", "2024-01-03"]),
        }
    )
    w = weekly_counts(a)
    assert list(w.columns) == list(pd.date_range("2024-01-01", periods=3, freq="7D"))
    assert w.loc["x"].tolist() == [1, 0, 1]
    assert w.loc["y"].tolist() == [1, 0, 0]


def test_resolve_as_of_stops_before_volume_collapse():
    w = weekly_frame({"t": [100] * 30 + [20, 5]})
    assert resolve_as_of(w) == w.columns[29]
    assert resolve_as_of(weekly_frame({"t": [100] * 30})) == pd.Timestamp(
        weekly_frame({"t": [100] * 30}).columns[-1]
    )


def test_backtest_detection_grows_with_lift():
    rng = np.random.default_rng(1)
    w = weekly_frame({f"t{i}": rng.poisson(60, 60).tolist() for i in range(20)})
    out = backtest(w, CFG, lifts=(1.2, 2.0, 3.0), n_trials=300)
    rates = list(out["detection_rate"].values())
    assert rates[0] <= rates[1] <= rates[2]
    assert rates[2] > 0.95
    assert out["alert_rate"] < 0.02


def test_threshold_sensitivity_is_monotone():
    from signalqueue.spikes import threshold_sensitivity

    rng = np.random.default_rng(2)
    w = weekly_frame({f"t{i}": rng.poisson(40, 50).tolist() for i in range(10)})
    rows = threshold_sensitivity(w, CFG, thresholds=(2.5, 3.5))
    assert rows[0]["alert_rate"] >= rows[1]["alert_rate"]
    assert rows[0]["2x_baseline"] >= rows[1]["2x_baseline"]
