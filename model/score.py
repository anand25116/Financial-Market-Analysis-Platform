"""Score a file of new applications: check it against the contract, then add a default probability.

    python -m model.score applications.csv scored.csv

A file that breaks the contract is not scored; the reasons are printed and the exit code is 1.
"""
import sys

import joblib
import pandas as pd

from model.contract import to_features, validate
from pipeline.config import ARTIFACTS


def score(df: pd.DataFrame, bundle=None) -> pd.DataFrame:
    errors = validate(df)
    if errors:
        raise ValueError("\n".join(errors))
    bundle = bundle or joblib.load(ARTIFACTS / "model.joblib")
    X = to_features(df)[bundle["features"]]
    return df.assign(default_probability=bundle["model"].predict_proba(X)[:, 1].round(4))


def main():
    src, dst = sys.argv[1], sys.argv[2]
    df = pd.read_csv(src, dtype={"emp_length": "string"})
    try:
        out = score(df)
    except ValueError as e:
        print(f"{src} was not scored:\n{e}")
        sys.exit(1)
    out.to_csv(dst, index=False)
    print(f"scored {len(out)} applications -> {dst}")


if __name__ == "__main__":
    main()
