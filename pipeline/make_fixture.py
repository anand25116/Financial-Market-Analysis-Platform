"""Write tests/fixtures/loans_sample.csv.gz: 2% of the real loans from every issue month (seeded), in the
source's own format, so CI can run the whole pipeline without downloading 168 MB."""
import sys
from pathlib import Path

import pandas as pd

from pipeline.config import ROOT, SOURCE_FILE

OUT = ROOT / "tests" / "fixtures" / "loans_sample.csv.gz"


def main(src: Path = SOURCE_FILE):
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    # at least one loan per month, so the sample has no gaps in the loan book
    keep = []
    for _, g in df.groupby("issue_d"):
        keep.extend(g.sample(n=max(1, round(len(g) * 0.02)), random_state=7).index)
    sample = df.loc[sorted(keep)]  # keep source order
    # borrowers' free-text title and description aren't used by the pipeline; leave them out of the repo
    sample = sample.assign(title="", desc="")
    sample.to_csv(OUT, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{len(sample)} rows -> {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE_FILE)
