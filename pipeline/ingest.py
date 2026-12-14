"""Bronze: land the raw Lending Club file as one parquet partition per issue month.

The source is a single CSV, but a real loan book arrives month by month, so the landing is
partitioned by issue month and can stop at any month (--through). Re-landing a month replaces
that partition, so a load can be repeated safely. Every load is appended to data/bronze/_loads.jsonl
with the file's checksum, so you can tell exactly which file produced the warehouse.
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from pipeline.config import BRONZE, LOAD_LOG, SOURCE_FILE, SOURCE_URL

# raw columns, read as text where the source mixes formats; nothing is cleaned here
DTYPES = {"id": "int64", "issue_d": "string", "revenue": "float64", "dti_n": "float64", "loan_amnt": "float64",
          "fico_n": "float64", "experience_c": "float64", "emp_length": "string", "purpose": "string",
          "home_ownership_n": "string", "addr_state": "string", "zip_code": "string", "Default": "int64",
          "title": "string", "desc": "string"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dest: Path = SOURCE_FILE) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)
    return dest


def land(src: Path, through: str | None = None, months: list[str] | None = None, out: Path = BRONZE) -> dict:
    df = pd.read_csv(src, dtype=DTYPES, keep_default_na=True)
    df["issue_month"] = pd.to_datetime(df["issue_d"], format="%b-%Y").dt.strftime("%Y-%m")
    if through:
        df = df[df["issue_month"] <= through]
    if months:
        df = df[df["issue_month"].isin(months)]
    df["_source_row"] = df.index.astype("int64")
    loaded_at = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("us")
    df["_loaded_at"] = loaded_at  # the warehouse uses this to pick up exactly the months that were re-landed
    written = {}
    for month, part in df.groupby("issue_month", sort=True):
        d = out / f"issue_month={month}"
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "part.parquet.tmp"
        part.drop(columns="issue_month").to_parquet(tmp, index=False)
        tmp.replace(d / "part.parquet")  # atomic swap: a crashed load never leaves half a month
        written[month] = len(part)
    entry = {"loaded_at": loaded_at.isoformat() + "Z", "source": str(src.name),
             "sha256": sha256(src), "source_rows": int(len(df)), "months": len(written),
             "first_month": min(written) if written else None, "last_month": max(written) if written else None}
    LOAD_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOAD_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, help="local copy of the CSV; downloaded from Zenodo if left out")
    ap.add_argument("--through", help="land issue months up to and including YYYY-MM")
    a = ap.parse_args()
    src = a.src or download()
    print(json.dumps(land(src, through=a.through)))


if __name__ == "__main__":
    main()
