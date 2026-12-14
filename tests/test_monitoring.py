import numpy as np
import pandas as pd

from model.policy import curve
from monitor.drift import numeric_bins, psi, shares_categorical, shares_numeric


def test_psi_is_zero_for_identical_and_grows_with_shift():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(700, 30, 50_000))
    edges = numeric_bins(base)
    e = shares_numeric(base, edges)
    assert psi(e, shares_numeric(pd.Series(rng.normal(700, 30, 50_000)), edges)) < 0.01
    assert psi(e, shares_numeric(pd.Series(rng.normal(715, 30, 50_000)), edges)) > 0.1


def test_missing_values_count_as_drift():
    base = pd.Series(np.arange(1000, dtype=float))
    edges = numeric_bins(base)
    later = base.copy()
    later[:300] = np.nan
    assert psi(shares_numeric(base, edges), shares_numeric(later, edges)) > 0.25


def test_new_categories_land_in_other():
    s = shares_categorical(pd.Series(["a", "b", "zzz"]), ["a", "b"])
    assert s.tolist() == [1 / 3, 1 / 3, 1 / 3]


def test_policy_curve_ends_at_base_rate_and_model_beats_random():
    rng = np.random.default_rng(1)
    p = rng.random(20_000)
    y = (rng.random(20_000) < p * 0.5).astype(int)  # higher score, more defaults
    c = curve(y, p)
    assert c[-1]["approval_rate"] == 1.0 and abs(c[-1]["default_rate"] - y.mean()) < 1e-4
    assert c[0]["default_rate"] < y.mean() / 3
    assert all(a["default_rate"] <= b["default_rate"] + 1e-9 for a, b in zip(c, c[1:]))
