"""The model's inputs, in one place, so training, scoring and monitoring can't drift apart."""
import duckdb
import pandas as pd

from pipeline.config import WAREHOUSE

NUMERIC = ["loan_amount", "log_income", "loan_to_income", "dti", "fico", "emp_length_years"]
FLAGS = ["dti_unknown", "emp_length_unknown"]
CATEGORICAL = ["purpose", "home_ownership", "addr_state"]
FEATURES = NUMERIC + FLAGS + CATEGORICAL
TARGET = "is_default"


def load(splits=("train", "valid", "test"), db=WAREHOUSE) -> pd.DataFrame:
    con = duckdb.connect(str(db), read_only=True)
    q = f"""select loan_id, issue_month, issue_year, split, {', '.join(FEATURES)}, {TARGET}
            from model_features where split in ({', '.join(repr(s) for s in splits)}) order by loan_id"""
    df = con.sql(q).df()
    for c in NUMERIC:
        df[c] = df[c].astype("float64")  # nullable ints become NaN, which the imputer understands
    for c in FLAGS:
        df[c] = df[c].astype(int)
    return df
