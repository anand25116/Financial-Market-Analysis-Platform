"""The input contract for scoring new applications, and the one Python copy of the cleaning rules.

Applications arrive in the source's raw format. They are checked here first: a file with missing columns,
wrong types or impossible values is rejected with every reason listed, instead of being scored quietly.
`to_features` must match the dbt staging model exactly; tests/test_contract.py checks that on real rows.
"""
import numpy as np
import pandas as pd

from model.features import CATEGORICAL, FEATURES, FLAGS, NUMERIC

PURPOSES = {"debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase", "medical",
            "small_business", "car", "moving", "vacation", "house", "wedding", "renewable_energy", "educational"}
HOME = {"RENT", "MORTGAGE", "OWN", "OTHER", "NONE", "ANY"}
STATES = {"AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC", "DE", "FL", "GA", "HI", "IA", "ID", "IL", "IN", "KS", "KY",
          "LA", "MA", "MD", "ME", "MI", "MN", "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ", "NM", "NV", "NY", "OH",
          "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA", "WI", "WV", "WY"}
EMP = {"< 1 year", "1 year", "10+ years", "NI"} | {f"{i} years" for i in range(2, 10)}

# column: (kind, rule) — kind "num" needs a number in [lo, hi]; kind "set" needs a value from the set
CONTRACT = {
    "loan_amnt": ("num", (500, 40000)),
    "revenue": ("num", (0, 20_000_000)),
    "dti_n": ("num", (-1, 999)),          # 999 means unknown in the source; cleaned below
    "fico_n": ("num", (300, 850)),
    "emp_length": ("set", EMP),
    "purpose": ("set", PURPOSES),
    "home_ownership_n": ("set", HOME),
    "addr_state": ("set", STATES),
}


def validate(df: pd.DataFrame) -> list[str]:
    """Every reason the file can't be scored. Empty list means it can."""
    errors = [f"missing column: {c}" for c in CONTRACT if c not in df.columns]
    if errors:
        return errors
    if df.empty:
        return ["file has no rows"]
    for col, (kind, rule) in CONTRACT.items():
        s = df[col]
        if kind == "num":
            v = pd.to_numeric(s, errors="coerce")
            bad = v.isna() | (v < rule[0]) | (v > rule[1])
            msg = f"must be a number from {rule[0]} to {rule[1]}"
        else:
            bad = ~s.astype("string").isin(rule).fillna(False)
            msg = "is not an allowed value"
        for i in np.flatnonzero(bad.to_numpy())[:5]:
            v = s.iloc[i]
            shown = repr(v) if isinstance(v, str) else str(v)
            errors.append(f"row {i + 1}: {col}={shown} {msg}")
        if bad.sum() > 5:
            errors.append(f"{col}: {int(bad.sum()) - 5} more rows like that")
    return errors


def emp_years(v):
    if v == "< 1 year":
        return 0.0
    if v == "10+ years":
        return 10.0
    if isinstance(v, str) and v.split(" ")[0].isdigit():
        return float(v.split(" ")[0])
    return np.nan  # 'NI' = not informed


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Same rules as dbt/models/staging/stg_loans.sql + marts/model_features.sql."""
    out = pd.DataFrame(index=df.index)
    amount = pd.to_numeric(df["loan_amnt"]).astype(float)
    income = pd.to_numeric(df["revenue"]).astype(float)
    dti = pd.to_numeric(df["dti_n"]).astype(float)
    unknown = (dti < 0) | (dti > 100)
    out["loan_amount"] = amount
    out["log_income"] = np.log(income + 1)
    out["loan_to_income"] = amount / income.replace(0, np.nan)
    out["dti"] = dti.mask(unknown)
    out["fico"] = pd.to_numeric(df["fico_n"]).astype(float)
    out["emp_length_years"] = df["emp_length"].map(emp_years).astype(float)
    out["dti_unknown"] = unknown.astype(int)
    out["emp_length_unknown"] = out["emp_length_years"].isna().astype(int)
    out["purpose"] = df["purpose"].astype(str)
    out["home_ownership"] = df["home_ownership_n"].astype(str)
    out["addr_state"] = df["addr_state"].astype(str)
    assert list(out.columns) == NUMERIC + FLAGS + CATEGORICAL == FEATURES
    return out
