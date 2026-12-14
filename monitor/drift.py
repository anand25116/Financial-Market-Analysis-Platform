"""Population stability (PSI) of every model input, quarter by quarter, against the training borrowers,
plus how far the model's average prediction is from the actual default rate in that quarter.

PSI under 0.1 is usually read as stable, 0.1-0.25 as a moderate shift, over 0.25 as a major one.
"""
import json

import numpy as np
import pandas as pd

from model.features import CATEGORICAL, FEATURES, FLAGS, NUMERIC
from pipeline.config import ARTIFACTS, REPORTS

EPS = 1e-4


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI between two vectors of bin shares (each summing to 1)."""
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_bins(x: pd.Series, n=10) -> np.ndarray:
    edges = np.unique(np.nanquantile(x.dropna(), np.linspace(0, 1, n + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def shares_numeric(x: pd.Series, edges) -> np.ndarray:
    """Decile shares, with missing values as their own bin (a rise in 'unknown' is drift too)."""
    counts = np.histogram(x.dropna(), bins=edges)[0]
    out = np.append(counts, x.isna().sum()).astype(float)
    return out / out.sum()


def shares_categorical(x: pd.Series, levels) -> np.ndarray:
    v = x.astype(str).where(x.astype(str).isin(levels), "__other__")
    s = v.value_counts().reindex(list(levels) + ["__other__"], fill_value=0).to_numpy(float)
    return s / s.sum()


def main():
    base = pd.read_parquet(ARTIFACTS / "train_features.parquet")
    te = pd.read_parquet(ARTIFACTS / "test_scores.parquet")
    te["quarter"] = pd.PeriodIndex(te["issue_month"], freq="M").asfreq("Q").astype(str)
    ref = {}
    for c in NUMERIC:
        edges = numeric_bins(base[c])
        ref[c] = ("num", edges, shares_numeric(base[c], edges))
    for c in FLAGS + CATEGORICAL:
        levels = sorted(base[c].astype(str).unique())
        ref[c] = ("cat", levels, shares_categorical(base[c], levels))
    rows = []
    for q, g in te.groupby("quarter", sort=True):
        r = {"quarter": q, "loans": int(len(g)), "actual_default_rate": round(float(g.is_default.mean()), 4),
             "predicted_default_rate": round(float(g.score.mean()), 4), "psi": {}}
        for c in FEATURES:
            kind, spec, e = ref[c]
            a = shares_numeric(g[c], spec) if kind == "num" else shares_categorical(g[c], spec)
            r["psi"][c] = round(psi(e, a), 4)
        r["max_psi_feature"] = max(r["psi"], key=r["psi"].get)
        r["status"] = "major shift" if max(r["psi"].values()) > 0.25 else "moderate shift" if max(r["psi"].values()) > 0.1 else "stable"
        rows.append(r)
        print(q, r["status"], r["max_psi_feature"], r["psi"][r["max_psi_feature"]], r["actual_default_rate"], r["predicted_default_rate"])
    (REPORTS / "drift.json").write_text(json.dumps({"reference": "training loans 2007-2014", "quarters": rows}, indent=1))


if __name__ == "__main__":
    main()
