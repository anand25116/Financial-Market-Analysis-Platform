"""What the model is worth to a lender: if you approve only the lowest-risk X% of applicants,
what default rate do you end up with, and what share of the defaults do you avoid?
Computed on the 2016-2018 test loans, which the model never saw."""
import json

import numpy as np
import pandas as pd

from pipeline.config import ARTIFACTS, REPORTS


def curve(y: np.ndarray, p: np.ndarray, steps=np.arange(0.05, 1.0001, 0.05)) -> list[dict]:
    order = np.argsort(p, kind="stable")
    y = y[order]
    total_bad, n = y.sum(), len(y)
    rows = []
    for a in steps:
        k = int(round(a * n))
        approved_bad = y[:k].sum()
        rows.append({"approval_rate": round(float(a), 2), "approved": k,
                     "default_rate": round(float(approved_bad / k), 4) if k else None,
                     "defaults_avoided": round(float(1 - approved_bad / total_bad), 4)})
    return rows


def main():
    te = pd.read_parquet(ARTIFACTS / "test_scores.parquet")
    y, p = te["is_default"].to_numpy(), te["score"].to_numpy()
    rng = np.random.default_rng(0)
    out = {"loans": int(len(y)), "base_default_rate": round(float(y.mean()), 4),
           "model": curve(y, p),
           # reference: approving at random gives the base rate at every approval level
           "random": curve(y, rng.random(len(y))),
           # reference: the simplest rule a lender might use, sorting on FICO alone
           "fico_only": curve(y, -te["fico"].to_numpy()),
           "by_year": {int(yr): curve(y[te.issue_year == yr], p[te.issue_year == yr], steps=np.array([0.5, 0.7, 0.8, 0.9, 1.0]))
                       for yr in sorted(te.issue_year.unique())}}
    (REPORTS / "policy.json").write_text(json.dumps(out, indent=1))
    at = {r["approval_rate"]: r for r in out["model"]}
    fico = {r["approval_rate"]: r for r in out["fico_only"]}
    print("approve 70%:", at[0.7], "fico only:", fico[0.7], "base", out["base_default_rate"])


if __name__ == "__main__":
    main()
