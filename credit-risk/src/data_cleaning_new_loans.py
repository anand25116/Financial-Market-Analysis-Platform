import pandas as pd
from pathlib import Path

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FULL_DATA_PATH = PROCESSED_DIR / "realistic_loans.csv"  # must have 'Default' column

# -------------------------
# Load the dataset
# -------------------------
df = pd.read_csv(FULL_DATA_PATH)

# -------------------------
# Drop the 'Default' column for prediction
# -------------------------
df_new = df.drop(columns=['Default'])
df_new.to_csv(PROCESSED_DIR / "new_loans.csv", index=False)

print(f"Created new_loans.csv with {len(df_new)} rows")
