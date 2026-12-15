# src/preprocess.py
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib
import scipy
import re  # for robust emp_length parsing

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PARQUET = BASE_DIR / "data" / "processed" / "loans_raw.parquet"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"

# Ensure processed and models directories exist
PROCESSED_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# -------------------------
# Load raw parquet
# -------------------------
df = pd.read_parquet(RAW_PARQUET)

# -------------------------
# Drop irrelevant columns
# -------------------------
df = df.drop(columns=["id", "title", "desc", "zip_code"])

# -------------------------
# Convert emp_length to numeric safely
# -------------------------
def parse_emp_length(val):
    """
    Converts emp_length column to numeric:
    - '< 1 year' -> 0
    - '10+ years' -> 10
    - 'NI', empty, or invalid -> 0
    - '3 years' -> 3
    """
    if pd.isnull(val):
        return 0
    val = str(val).strip()
    if val in ['< 1 year', '', 'NI']:
        return 0
    elif val == '10+ years':
        return 10
    else:
        # Extract first numeric value using regex
        match = re.search(r'\d+', val)
        if match:
            return int(match.group())
        else:
            return 0

df['emp_length'] = df['emp_length'].apply(parse_emp_length)

# -------------------------
# Convert issue_d to datetime
# -------------------------
df['issue_d'] = pd.to_datetime(df['issue_d'], format='%b-%Y', errors='coerce')
df['issue_year'] = df['issue_d'].dt.year
df['issue_month'] = df['issue_d'].dt.month
df = df.drop(columns=['issue_d'])

# -------------------------
# Define feature types
# -------------------------
numeric_features = [
    "loan_amnt", "revenue", "dti_n", "fico_n",
    "experience_c", "emp_length", "issue_year", "issue_month"
]
categorical_features = ["purpose", "home_ownership_n", "addr_state"]
target = "Default"

X = df[numeric_features + categorical_features]
y = df[target]

# -------------------------
# Preprocessing pipeline
# -------------------------
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# Fit transform to get processed array
X_processed = preprocessor.fit_transform(X)

# -------------------------
# Save processed data & preprocessor
# -------------------------
scipy.sparse.save_npz(PROCESSED_DIR / "X_processed.npz", X_processed)
y.to_csv(PROCESSED_DIR / "y_processed.csv", index=False)
joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")

# -------------------------
# Print status
# -------------------------
print("Preprocessing done.")
print("Processed feature matrix shape:", X_processed.shape)
print("Target vector shape:", y.shape)
print("Preprocessor saved to:", MODELS_DIR / "preprocessor.pkl")
print("Processed data saved to:", PROCESSED_DIR)        
