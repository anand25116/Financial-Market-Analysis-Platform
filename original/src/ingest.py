# src/ingest.py
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "raw" / "LC_loans_granting_model_dataset.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "loans_raw.parquet"

df = pd.read_csv(RAW_PATH, low_memory=False, dtype={"desc": str})
df.to_parquet(PROCESSED_PATH, index=False)

print(f"Saved raw parquet to {PROCESSED_PATH}")
print("Rows:", df.shape[0], "Columns:", df.shape[1])
