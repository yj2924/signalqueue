import numpy as np
import pytest

from signalqueue.eda import (
    HyperLogLog,
    benchmark_cardinality,
    cramers_v,
    proportion_ci,
)


def test_hyperloglog_estimate_within_error():
    hll = HyperLogLog(p=14)
    hll.update(f"customer-{i}" for i in range(50_000))
    rel_error = abs(hll.estimate() - 50_000) / 50_000
    assert rel_error < 4 * hll.standard_error


def test_hyperloglog_ignores_duplicates_and_merges():
    a, b = HyperLogLog(p=12), HyperLogLog(p=12)
    a.update([f"x{i}" for i in range(5_000)] * 3)
    b.update(f"x{i}" for i in range(2_500, 7_500))
    a.merge(b)
    assert abs(a.estimate() - 7_500) / 7_500 < 0.1


def test_hyperloglog_bad_precision():
    with pytest.raises(ValueError):
        HyperLogLog(p=2)


def test_benchmark_reports_both_counts():
    out = benchmark_cardinality([f"p{i % 3000}" for i in range(20_000)], p=12)
    assert out["exact"] == 3000
    assert out["relative_error"] < 0.1
    assert out["hll_memory_bytes"] == 4096


def test_cramers_v_bounds():
    assert cramers_v(np.array([[50, 50], [50, 50]])) == pytest.approx(0.0)
    assert cramers_v(np.array([[100, 0], [0, 100]])) == pytest.approx(1.0)


def test_proportion_ci_contains_estimate():
    p, lo, hi = proportion_ci(30, 100)
    assert lo < p < hi
    assert p == pytest.approx(0.3)


def test_proportion_ci_edges():
    p, lo, hi = proportion_ci(0, 50)
    assert p == 0 and lo == 0 and 0 < hi < 0.1
    p, lo, hi = proportion_ci(50, 50)
    assert p == 1 and hi == pytest.approx(1.0) and lo > 0.9


def test_hash64_is_stable():
    from signalqueue.eda import hash64

    assert hash64("COMPANY A") == hash64("COMPANY A")
    assert hash64("COMPANY A") != hash64("COMPANY B")
    assert 0 <= hash64("x") < 2**64
