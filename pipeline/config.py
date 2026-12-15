"""Paths and constants shared by every step."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# CREDIT_DATA_DIR lets tests and CI build into a scratch folder without touching ./data
DATA = Path(os.environ.get("CREDIT_DATA_DIR", ROOT / "data")).resolve()
RAW = DATA / "raw"
BRONZE = DATA / "bronze" / "loans"          # hive partitions: issue_month=YYYY-MM/part.parquet
LOAD_LOG = DATA / "bronze" / "_loads.jsonl"  # one line per load, append-only
WAREHOUSE = DATA / "warehouse.duckdb"
REPORTS = Path(os.environ.get("CREDIT_REPORTS_DIR", ROOT / "reports")).resolve()  # small JSON results, committed
ARTIFACTS = DATA / "artifacts"                 # fitted model and scored test set, not committed

SOURCE_URL = "https://zenodo.org/records/11295916/files/LC_loans_granting_model_dataset.csv?download=1"
SOURCE_FILE = RAW / "LC_loans_granting_model_dataset.csv"
