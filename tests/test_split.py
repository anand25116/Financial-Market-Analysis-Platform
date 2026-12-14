import duckdb


def test_out_of_time_split(built):
    con = duckdb.connect(str(built / "warehouse.duckdb"), read_only=True)
    r = dict((s, (lo, hi)) for s, lo, hi in con.sql(
        "select split, min(issue_month), max(issue_month) from model_features group by 1").fetchall())
    assert r["train"][1] < r["valid"][0] <= r["valid"][1] < r["test"][0]
    assert r["train"][1] == "2014-12" and r["test"][0] == "2016-01"


def test_no_outcome_columns_in_features(built):
    con = duckdb.connect(str(built / "warehouse.duckdb"), read_only=True)
    cols = {c[0] for c in con.sql("describe model_features").fetchall()}
    assert not cols & {"grade", "int_rate", "total_pymnt", "recoveries", "last_pymnt_d", "loan_status"}
