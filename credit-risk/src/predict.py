# src/predict.py
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
import scipy.sparse
import matplotlib.pyplot as plt
import seaborn as sns
import re

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_PATH = MODELS_DIR / "random_forest_smote.pkl"  # Random Forest

# -------------------------
# Load preprocessor and model
# -------------------------
print("Loading preprocessor and trained model...")
preprocessor = joblib.load(PREPROCESSOR_PATH)
model = joblib.load(MODEL_PATH)

# -------------------------
# Load new data
# -------------------------
NEW_DATA_PATH = PROCESSED_DIR / "new_loans.csv"
df_new = pd.read_csv(NEW_DATA_PATH)
print("New data loaded:", df_new.shape)

# -------------------------
# Preprocess new data
# -------------------------
numeric_features = ["loan_amnt", "revenue", "dti_n", "fico_n", "experience_c", "emp_length", "issue_year", "issue_month"]
categorical_features = ["purpose", "home_ownership_n", "addr_state"]

# emp_length parsing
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

df_new['emp_length'] = df_new['emp_length'].apply(parse_emp_length)

# issue_d to year/month
df_new['issue_d'] = pd.to_datetime(df_new['issue_d'], format='%b-%Y', errors='coerce')
df_new['issue_year'] = df_new['issue_d'].dt.year
df_new['issue_month'] = df_new['issue_d'].dt.month
df_new = df_new.drop(columns=['issue_d'])

# Transform
X_new = df_new[numeric_features + categorical_features]
X_new_processed = preprocessor.transform(X_new)

# -------------------------
# Predict default probabilities
# -------------------------
proba = model.predict_proba(X_new_processed)[:, 1]
df_new['default_proba'] = proba
df_new['predicted_default'] = (proba > 0.5).astype(int)

print("\nPredictions (first 5 rows):")
print(df_new[['loan_amnt', 'fico_n', 'dti_n', 'default_proba', 'predicted_default']].head())

print("\nExplanation:")
print(" - Each loan now has a predicted probability of default (`default_proba`).")
print(" - `predicted_default = 1` means the model thinks the loan is risky (probability > 0.5).")
print(" - `predicted_default = 0` means the model thinks the loan is safe (probability <= 0.5).")

# -------------------------
# Visualizations
# -------------------------
sns.set(style="whitegrid")

# 1. Default probability distribution
plt.figure(figsize=(10,5))
sns.histplot(df_new['default_proba'], bins=30, kde=True, color='skyblue')
plt.title("Default Probability Distribution")
plt.xlabel("Probability of Default")
plt.ylabel("Count")
plt.show()

print("\nGraph 1 Explanation:")
print(" - This shows the distribution of predicted default probabilities across all loans.")
print(" - If the distribution is skewed towards 0, most loans are low risk.")
print(" - If many loans have high probability near 1, the portfolio is riskier.")

# 2. Default vs FICO score
plt.figure(figsize=(10,5))
sns.boxplot(x='predicted_default', y='fico_n', data=df_new)
plt.title("FICO Score by Predicted Default")
plt.xlabel("Predicted Default (0=No, 1=Yes)")
plt.ylabel("FICO Score")
plt.show()

print("\nGraph 2 Explanation:")
print(" - This compares FICO scores between predicted safe loans (0) and risky loans (1).")
print(" - Typically, risky loans (1) should have lower FICO scores, validating model logic.")

# 3. Loan amount vs Default probability
plt.figure(figsize=(10,5))
sns.scatterplot(x='loan_amnt', y='default_proba', hue='predicted_default', data=df_new, alpha=0.6)
plt.title("Loan Amount vs Default Probability")
plt.xlabel("Loan Amount")
plt.ylabel("Default Probability")
plt.show()

print("\nGraph 3 Explanation:")
print(" - Each point is a loan. X-axis is loan amount, Y-axis is default probability.")
print(" - Red (1) loans are predicted risky, blue (0) are safe.")
print(" - Helps see if larger loans tend to be riskier or not.")

# -------------------------
# Feature importance (Random Forest)
# -------------------------
feature_names = numeric_features + list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))
importances = model.feature_importances_
feat_imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=False).head(20)

plt.figure(figsize=(12,6))
sns.barplot(x='importance', y='feature', data=feat_imp_df, palette='viridis')
plt.title("Top 20 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()

print("\nGraph 4 Explanation:")
print(" - This shows which features the Random Forest found most important for prediction.")
print(" - Higher importance means the model relied more on that feature.")
print(" - Example: If `fico_n` is very important, credit score drives risk predictions.")

# -------------------------
# Top 5 High-Risk Loans
# -------------------------
top5_risky = df_new.sort_values(by='default_proba', ascending=False).head(5)
print("\nTop 5 High-Risk Loans:")
print(top5_risky[['loan_amnt', 'fico_n', 'dti_n', 'addr_state', 'purpose', 'default_proba', 'predicted_default']])

plt.figure(figsize=(12,6))
sns.barplot(
    x='default_proba',
    y=top5_risky.index.astype(str),
    data=top5_risky,
    hue='addr_state',
    dodge=False,
    palette='Reds'
)
for idx, row in enumerate(top5_risky.itertuples()):
    plt.text(
        row.default_proba + 0.01,
        idx,
        f"{row.default_proba:.2f} | {row.purpose}",
        va='center'
    )

plt.title("Top 5 High-Risk Loans by Default Probability")
plt.xlabel("Predicted Default Probability")
plt.ylabel("Loan Index")
plt.legend(title='State', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xlim(0, 1.05)
plt.tight_layout()
plt.show()

print("\nGraph 5 Explanation:")
print(" - Highlights the 5 loans with the highest predicted default probabilities.")
print(" - Useful for credit analysts to quickly review and possibly reject or further investigate.")
print(" - Annotations show probability and loan purpose for better context.")

# -------------------------
# Save predictions
# -------------------------
df_new.to_csv(PROCESSED_DIR / "new_loans_predictions.csv", index=False)
print("\nPredictions saved to new_loans_predictions.csv")
