# src/evaluate.py
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    precision_score,
    recall_score
)
import re

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_PATH = MODELS_DIR / "random_forest_smote.pkl"
FULL_DATA_PATH = PROCESSED_DIR / "full_loans.csv"  # must have 'Default' column

# -------------------------
# Load model + preprocessor
# -------------------------
print("Loading model and preprocessor...")
preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

# -------------------------
# Load test data
# -------------------------
print("Loading dataset with labels...")
df = pd.read_csv(FULL_DATA_PATH)

# -------------------------
# Preprocess emp_length
# -------------------------
def parse_emp_length(val):
    if pd.isnull(val):
        return 0
    val = str(val).strip()
    if val in ['< 1 year', '', 'NI']:
        return 0
    elif val == '10+ years':
        return 10
    match = re.search(r'\d+', val)
    return int(match.group()) if match else 0

df['emp_length'] = df['emp_length'].apply(parse_emp_length)

# Ensure issue_year and issue_month are numeric
df['issue_year'] = df['issue_year'].astype(int)
df['issue_month'] = df['issue_month'].astype(int)

# -------------------------
# Features & target
# -------------------------
target_col = "Default"  # 0 = safe, 1 = default
y = df[target_col]
numeric_features = ["loan_amnt", "revenue", "dti_n", "fico_n", "experience_c", "emp_length", "issue_year", "issue_month"]
categorical_features = ["purpose", "home_ownership_n", "addr_state"]

X = df[numeric_features + categorical_features]

# -------------------------
# Preprocess features
# -------------------------
X_processed = preprocessor.transform(X)

# -------------------------
# Predictions
# -------------------------
print("Generating predictions...")
y_proba = model.predict_proba(X_processed)[:, 1]
y_pred = (y_proba > 0.5).astype(int)  # default threshold

# -------------------------
# Metrics
# -------------------------
print("\n================ Model Evaluation ================")
print("ROC AUC:", roc_auc_score(y, y_proba))
print("\nClassification Report:")
print(classification_report(y, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred))

# -------------------------
# Curves
# -------------------------
print("\nPlotting ROC and Precision-Recall curves...")
RocCurveDisplay.from_predictions(y, y_proba)
plt.show()

PrecisionRecallDisplay.from_predictions(y, y_proba)
plt.show()

# -------------------------
# Threshold tuning
# -------------------------
print("\nThreshold tuning:")
thresholds = np.arange(0.1, 0.9, 0.1)
for t in thresholds:
    preds = (y_proba > t).astype(int)
    precision = precision_score(y, preds)
    recall = recall_score(y, preds)
    print(f"Threshold={t:.1f} | Precision={precision:.2f} | Recall={recall:.2f}")
