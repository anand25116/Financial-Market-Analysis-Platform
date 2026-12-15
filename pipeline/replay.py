"""Replay the loan book the way it would really arrive: land everything up to a start month, then one
quarter at a time, running `dbt build` (models + every data test) after each load. Finally re-land a month
that is already loaded, to prove a repeated load replaces it instead of duplicating it.

    python -m pipeline.replay --src tests/fixtures/loans_sample.csv.gz --start 2015-12 --end 2016-12
"""
import argparse
import subprocess
from pathlib import Path

import duckdb
import pandas as pd

from pipeline.config import DATA, ROOT, WAREHOUSE
from pipeline.ingest import land


def dbt_build(full_refresh=False):
    cmd = ["dbt", "build", "--profiles-dir", ".", "--quiet"] + (["--full-refresh"] if full_refresh else [])
    env = {**__import__("os").environ, "CREDIT_DATA_DIR": str(DATA), "DBT_SEND_ANONYMOUS_USAGE_STATS": "false"}
    subprocess.run(cmd, cwd=ROOT / "dbt", check=True, env=env)


def book():
    with duckdb.connect(str(WAREHOUSE), read_only=True) as con:
        return con.sql("select count(*), count(distinct loan_id), max(issue_month) from fct_loans").fetchone()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--start", default="2015-12")
    ap.add_argument("--end", default="2018-12")
    a = ap.parse_args()
    land(a.src, through=a.start)
    dbt_build(full_refresh=True)
    print("initial load through", a.start, "-> loans, distinct, last month:", book())
    months = pd.period_range(pd.Period(a.start, "M") + 1, a.end, freq="M").astype(str)
    for q in sorted(set(pd.PeriodIndex(months, freq="M").asfreq("Q").astype(str))):
        batch = [m for m in months if str(pd.Period(m, "M").asfreq("Q")) == q]
        land(a.src, months=batch)
        dbt_build()
        print(f"loaded {q} ({batch[0]}..{batch[-1]}) ->", book())
    before = book()
    land(a.src, months=[months[0]])  # a repeated load of a month that is already in the book
    dbt_build()
    after = book()
    assert before == after, (before, after)
    print("re-landed", months[0], "-> unchanged:", after)


if __name__ == "__main__":
    main()
