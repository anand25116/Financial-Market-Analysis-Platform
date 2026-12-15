"""Re-run the project's original recipe, then test it the honest way, so the README can show the difference.

Original recipe (original/src/preprocess.py + train_model.py): fit the scaler and one-hot encoder on ALL loans,
including issue year and month as features, split at random 80/20, oversample defaults with SMOTE, train a
random forest (100 trees, depth 10). Its evaluate.py then scored a synthetic file whose labels came from a
hand-written rule, so it never measured the model on real loans at all.

Here the same recipe is scored (a) on its own random 20% test set and (b) out of time, trained on 2007-2014 only and
scored on 2016-2018.
"""
import json
import re
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pipeline.config import BRONZE, REPORTS

NUM = ["loan_amnt", "revenue", "dti_n", "fico_n", "experience_c", "emp_length", "issue_year", "issue_month"]
CAT = ["purpose", "home_ownership_n", "addr_state"]


def emp(v):  # the original parser: unknown becomes 0 years
    if pd.isnull(v):
        return 0
    v = str(v).strip()
    if v in ("< 1 year", "", "NI"):
        return 0
    if v == "10+ years":
        return 10
    m = re.search(r"\d+", v)
    return int(m.group()) if m else 0


def frame():
    df = pd.read_parquet(BRONZE)  # all landed months
    df["emp_length"] = df["emp_length"].map(emp)
    d = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df["issue_year"], df["issue_month"] = d.dt.year, d.dt.month
    return df


def fit_score(X_fit_pre, Xtr, ytr, Xte, yte, seed=42):
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    pre.fit(X_fit_pre)
    # same SMOTE as the original (5 neighbours); the neighbour search just runs on every core
    smote = SMOTE(random_state=seed, k_neighbors=NearestNeighbors(n_neighbors=6, n_jobs=-1))
    t = time.time()
    Xr, yr = smote.fit_resample(pre.transform(Xtr), ytr)
    print(f"  SMOTE {len(yr)} rows in {time.time() - t:.0f}s", flush=True)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1).fit(Xr, yr)
    print(f"  forest trained in {time.time() - t:.0f}s", flush=True)
    p = rf.predict_proba(pre.transform(Xte))[:, 1]
    return {"auc": round(float(roc_auc_score(yte, p)), 4), "mean_pred": round(float(p.mean()), 4),
            "default_rate": round(float(np.mean(yte)), 4), "test_loans": int(len(yte))}


def main():
    df = frame()
    X, y = df[NUM + CAT], df["Default"].to_numpy()
    out = {}
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    out["random_split"] = fit_score(X, Xtr, ytr, Xte, yte)  # preprocessor fit on everything, as in the original
    print("random split", out["random_split"])
    tr, te = df.issue_year <= 2014, df.issue_year >= 2016
    out["out_of_time"] = fit_score(X[tr], X[tr], y[tr], X[te], y[te])
    print("out of time", out["out_of_time"])
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "original_method.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
