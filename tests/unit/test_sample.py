import pandas as pd

from signalqueue.sample import company_split, in_sample, temporal_split


def test_in_sample_fraction_and_determinism():
    ids = range(20_000)
    share = sum(in_sample(i, 0.1) for i in ids) / 20_000
    assert 0.09 < share < 0.11
    assert [in_sample(i, 0.1) for i in range(50)] == [in_sample(i, 0.1) for i in range(50)]
    assert all(in_sample(i, 1.0) for i in range(100))


def test_temporal_split_boundaries():
    dates = pd.Series(pd.to_datetime(["2024-06-30", "2024-07-01", "2025-06-30", "2025-07-01"]))
    assert temporal_split(dates, "2024-07-01", "2025-07-01").tolist() == [
        "train",
        "validation",
        "validation",
        "test",
    ]


def test_company_split_keeps_company_together():
    companies = [f"company-{i}" for i in range(2000)]
    splits = [company_split(c) for c in companies]
    assert splits == [company_split(c) for c in companies]
    share = pd.Series(splits).value_counts(normalize=True)
    assert 0.75 < share["train"] < 0.85
    assert set(share.index) == {"train", "validation", "test"}
