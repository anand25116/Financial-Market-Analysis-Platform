import duckdb
import numpy as np
import pandas as pd

from model.contract import to_features, validate
from model.features import FEATURES

GOOD = {"loan_amnt": 10000, "revenue": 60000, "dti_n": 18.5, "fico_n": 700, "emp_length": "3 years",
        "purpose": "credit_card", "home_ownership_n": "RENT", "addr_state": "NJ"}


def test_good_application_passes():
    assert validate(pd.DataFrame([GOOD])) == []


def test_every_problem_is_reported():
    bad = pd.DataFrame([{**GOOD, "fico_n": 900, "purpose": "crypto"}, {**GOOD, "addr_state": "XX"}])
    errs = validate(bad)
    assert any("fico_n=900" in e for e in errs)
    assert any("purpose='crypto'" in e for e in errs)
    assert any("row 2: addr_state='XX'" in e for e in errs)


def test_missing_column_is_rejected():
    assert validate(pd.DataFrame([{k: v for k, v in GOOD.items() if k != "fico_n"}])) == ["missing column: fico_n"]


def test_unknown_values_become_flags():
    f = to_features(pd.DataFrame([{**GOOD, "dti_n": 999, "emp_length": "NI"}, {**GOOD, "emp_length": "10+ years"}]))
    assert np.isnan(f.dti[0]) and f.dti_unknown[0] == 1
    assert np.isnan(f.emp_length_years[0]) and f.emp_length_unknown[0] == 1
    assert f.emp_length_years[1] == 10


def test_python_cleaning_matches_dbt(built):
    """Scoring cleans in Python, training data was cleaned in SQL: they must agree on every real row."""
    con = duckdb.connect(str(built / "warehouse.duckdb"), read_only=True)
    raw = con.sql(f"select * from read_parquet('{built}/bronze/loans/*/part.parquet', hive_partitioning=true) order by id").df()
    sql = con.sql(f"select loan_id, {', '.join(FEATURES)} from model_features order by loan_id").df()
    assert validate(raw) == []
    py = to_features(raw)
    assert (raw["id"].to_numpy() == sql["loan_id"].to_numpy()).all()
    for c in FEATURES:
        a, b = py[c].to_numpy(), sql[c].to_numpy()
        if c in ("purpose", "home_ownership", "addr_state"):
            assert (a == b.astype(str)).all(), c
        else:
            np.testing.assert_allclose(a.astype(float), pd.to_numeric(pd.Series(b), errors="coerce").astype(float).to_numpy(),
                                       rtol=1e-9, equal_nan=True, err_msg=c)


def test_train_then_score_end_to_end(built, tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    env = {**os.environ, "CREDIT_DATA_DIR": str(built), "CREDIT_REPORTS_DIR": str(tmp_path)}
    subprocess.run([sys.executable, "-m", "model.train"], env=env, check=True, capture_output=True)
    import joblib
    from model.score import score
    bundle = joblib.load(built / "artifacts" / "model.joblib")
    apps = pd.DataFrame([GOOD, {**GOOD, "fico_n": 640, "dti_n": 38, "revenue": 30000, "loan_amnt": 30000}])
    out = score(apps, bundle)
    assert out.default_probability.between(0, 1).all()
    assert out.default_probability[1] > out.default_probability[0]  # riskier borrower, higher probability
    import pytest
    with pytest.raises(ValueError, match="fico_n"):
        score(pd.DataFrame([{**GOOD, "fico_n": 9000}]), bundle)
