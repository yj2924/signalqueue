import numpy as np
import pandas as pd
import pytest

from signalqueue.priority import score, theme_stats, window_bounds

CFG = {
    "spikes": {"baseline_weeks": 4, "z_threshold": 3.5, "min_weekly_count": 1},
    "priority": {
        "min_complaints": 30,
        "lookback_weeks": 4,
        "company_concentration_flag": 0.6,
        "template_flag": 0.5,
        "weights": {"volume": 0.30, "growth": 0.25, "severity": 0.30, "response": 0.15},
    },
}


def stats_frame() -> pd.DataFrame:
    s = pd.DataFrame(
        {
            "product_group": ["payments", "credit_card", "mortgage", "payments"],
            "n": [500, 100, 40, 10],
            "growth_z": [6.0, 0.5, 1.0, 9.0],
            "severity_share": [0.5, 0.1, 0.3, 0.9],
            "response_gap": [0.6, 0.2, 0.4, 0.9],
            "top_company_share": [0.2, 0.7, 0.3, 1.0],
            "share_fraud_or_identity_theft": [0.1, 0.0, 0.0, 0.0],
            "share_money_lost": [0.4, 0.05, 0.0, 0.0],
            "share_account_frozen": [0.2, 0.0, 0.0, 0.0],
            "share_home_or_wage_loss": [0.0, 0.0, 0.3, 0.0],
        },
        index=["payments:00", "credit_card:01", "mortgage:02", "payments:03"],
    )
    s["spiking"] = s["growth_z"] >= 3.5
    return s


def test_weights_sum_to_one_and_score_range():
    assert sum(CFG["priority"]["weights"].values()) == pytest.approx(1.0)
    out = score(stats_frame(), CFG)
    ranked = out[out["eligible"]]
    assert ranked["priority"].between(0, 100).all()
    # the top theme is the largest, fastest-growing, most severe one
    assert ranked.index[0] == "payments:00"
    assert ranked.loc["payments:00", "priority"] == pytest.approx(100.0)


def test_min_complaints_and_concentration():
    out = score(stats_frame(), CFG)
    assert not out.loc["payments:03", "eligible"]
    assert np.isnan(out.loc["payments:03", "priority"])
    assert out.loc["payments:03", "action"] == "not ranked (too few complaints)"
    assert out.loc["credit_card:01", "concentrated"]
    assert not out.loc["payments:00", "concentrated"]


def test_actions_and_owners():
    out = score(stats_frame(), CFG)
    assert out.loc["payments:00", "action"] == "investigate now"
    assert out.loc["payments:00", "owner"] == "Payments operations & CX"
    assert out.loc["mortgage:02", "owner"] == "Servicing & collections policy"
    assert out.loc["credit_card:01", "owner"] == "Product & CX"


def test_theme_stats_from_assignments():
    as_of = pd.Timestamp("2024-02-26")
    start, end = window_bounds(as_of, 4)
    assert (start, end) == (pd.Timestamp("2024-02-05"), pd.Timestamp("2024-03-03"))
    dates = pd.date_range("2024-01-01", "2024-03-03", freq="D")
    a = pd.DataFrame(
        {
            "theme": "payments:00",
            "product_group": "payments",
            "date_received": dates,
            "company": ["A"] * 50 + ["B"] * (len(dates) - 50),
            "company_response": "Closed with explanation",
            "timely_response": True,
            "severe": [True, False] * (len(dates) // 2) + [True] * (len(dates) % 2),
            "fraud_or_identity_theft": False,
            "money_lost": True,
            "account_frozen": False,
            "home_or_wage_loss": False,
        }
    )
    weeks = pd.date_range("2024-01-01", periods=9, freq="7D")
    weekly = pd.DataFrame([[7] * 9], index=["payments:00"], columns=weeks)
    s = theme_stats(a, weekly, as_of, CFG)
    row = s.loc["payments:00"]
    assert row["n"] == 28
    assert row["no_relief_share"] == 1.0
    assert row["untimely_share"] == 0.0
    assert row["response_gap"] == 0.5
    assert row["top_company_share"] == pytest.approx(15 / 28)  # company A: Feb 5-19


def test_template_share_and_flag():
    as_of = pd.Timestamp("2024-01-01")
    n = 40
    a = pd.DataFrame(
        {
            "theme": ["t:00"] * n,
            "product_group": "payments",
            "date_received": pd.Timestamp("2024-01-02"),
            "company": [f"C{i}" for i in range(n)],
            "company_response": "Closed with monetary relief",
            "timely_response": True,
            "severe": False,
            "fraud_or_identity_theft": False,
            "money_lost": False,
            "account_frozen": False,
            "home_or_wage_loss": False,
            # 30 copies of one letter, 10 distinct narratives
            "text_hash": [7] * 30 + list(range(100, 110)),
        }
    )
    weekly = pd.DataFrame([[n]], index=["t:00"], columns=[as_of])
    s = theme_stats(a, weekly, as_of, {**CFG, "spikes": {**CFG["spikes"], "baseline_weeks": 1}})
    assert s.loc["t:00", "template_share"] == pytest.approx(0.75)
    assert s.loc["t:00", "no_relief_share"] == 0.0
    scored = score(s, CFG)
    assert bool(scored.loc["t:00", "templated"])
