"""Train on loans issued 2007-2014, choose on 2015, and report on 2016-2018, the way a lender would
actually use a model: on borrowers who apply after it was built.

Writes reports/model.json and artifacts/model.joblib.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from model.features import CATEGORICAL, FEATURES, FLAGS, NUMERIC, TARGET, load
from pipeline.config import ARTIFACTS, REPORTS


def logistic() -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("flag", "passthrough", FLAGS),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def boosted() -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC + FLAGS),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), CATEGORICAL),
    ], verbose_feature_names_out=False)
    n_num = len(NUMERIC + FLAGS)
    clf = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
        categorical_features=list(range(n_num, n_num + len(CATEGORICAL))), early_stopping=False, random_state=0)
    return Pipeline([("pre", pre), ("clf", clf)])


def ks(y, p) -> float:
    """Kolmogorov-Smirnov: the largest gap between the score distributions of good and bad loans."""
    order = np.argsort(p)
    y = np.asarray(y)[order]
    bad = np.cumsum(y) / max(y.sum(), 1)
    good = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(bad - good)))


def metrics(y, p) -> dict:
    return {"auc": round(float(roc_auc_score(y, p)), 4), "ks": round(ks(y, p), 4),
            "brier": round(float(brier_score_loss(y, p)), 4), "mean_pred": round(float(np.mean(p)), 4),
            "default_rate": round(float(np.mean(y)), 4), "loans": int(len(y))}


def calibration(y, p, bins=10) -> list:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    t = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
    return [{"decile": int(i) + 1, "predicted": round(r.pred, 4), "actual": round(r.actual, 4), "loans": int(r.n)} for i, r in t.iterrows()]


def main():
    t0 = time.time()
    df = load()
    tr, va, te = (df[df.split == s] for s in ("train", "valid", "test"))
    out = {"features": FEATURES, "split": {s: {"loans": int(len(d)), "first": d.issue_month.min(), "last": d.issue_month.max(),
                                              "default_rate": round(float(d[TARGET].mean()), 4)} for s, d in [("train", tr), ("valid", va), ("test", te)]},
           "models": {}}
    fitted = {}
    for name, make in [("logistic_regression", logistic), ("gradient_boosting", boosted)]:
        m = make().fit(tr[FEATURES], tr[TARGET])
        fitted[name] = m
        r = {"valid": metrics(va[TARGET], m.predict_proba(va[FEATURES])[:, 1])}
        out["models"][name] = r
        print(name, r["valid"], f"{time.time() - t0:.0f}s")
    best = max(fitted, key=lambda k: out["models"][k]["valid"]["auc"])
    out["chosen"] = best
    # default rates rose after 2014, so the raw model under-predicts. Re-fit only its scale (Platt) on 2015,
    # the most recent year it is allowed to see; the ranking, and so the AUC, doesn't change.
    calibrated = CalibratedClassifierCV(FrozenEstimator(fitted[best]), method="sigmoid").fit(va[FEATURES], va[TARGET])
    fitted[best + "_recalibrated_2015"] = calibrated
    out["models"][best + "_recalibrated_2015"] = {"valid": metrics(va[TARGET], calibrated.predict_proba(va[FEATURES])[:, 1])}
    final = best + "_recalibrated_2015"
    out["final"] = final
    # the test years are only looked at once, after the model is chosen
    for name, m in fitted.items():
        p = m.predict_proba(te[FEATURES])[:, 1]
        r = out["models"][name]
        r["test"] = metrics(te[TARGET], p)
        r["test_by_year"] = {int(y): metrics(te[TARGET][te.issue_year == y], p[te.issue_year == y]) for y in sorted(te.issue_year.unique())}
        if name in (best, final):
            r["test_calibration"] = calibration(te[TARGET].to_numpy(), p)
        if name == final:
            te = te.assign(score=p)
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({"model": fitted[final], "features": FEATURES, "name": final}, ARTIFACTS / "model.joblib")
    te[["loan_id", "issue_month", "issue_year", TARGET, "score"] + FEATURES].to_parquet(ARTIFACTS / "test_scores.parquet", index=False)
    # baseline reference for drift monitoring: the training borrowers
    tr[["issue_month"] + FEATURES].to_parquet(ARTIFACTS / "train_features.parquet", index=False)
    # the logistic model is small enough to publish as a scorecard
    lr = fitted["logistic_regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    out["logistic_coefficients"] = {n: round(float(c), 4) for n, c in zip(names, lr.named_steps["clf"].coef_[0])}
    out["logistic_intercept"] = round(float(lr.named_steps["clf"].intercept_[0]), 4)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "model.json").write_text(json.dumps(out, indent=1))
    print("chosen", best, json.dumps({k: v["test"] for k, v in out["models"].items()}), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
