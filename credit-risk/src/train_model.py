# src/train_model.py
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import scipy.sparse

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

from imblearn.over_sampling import SMOTE

# -------------------------
# Paths
# -------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# -------------------------
# Load processed data
# -------------------------
print("Loading processed data...")
X = scipy.sparse.load_npz(PROCESSED_DIR / "X_processed.npz")
y = pd.read_csv(PROCESSED_DIR / "y_processed.csv").values.ravel()

print("Feature matrix shape:", X.shape)
print("Target vector shape:", y.shape)

# -------------------------
# Train-test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------
# Apply SMOTE to balance classes
# -------------------------
print("\nApplying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("After SMOTE - X_train:", X_train_res.shape, "y_train:", y_train_res.shape)

# -------------------------
# Logistic Regression
# -------------------------
print("\nTraining Logistic Regression...")
logreg = LogisticRegression(max_iter=1000, n_jobs=-1)
logreg.fit(X_train_res, y_train_res)

y_pred_lr = logreg.predict(X_test)
y_proba_lr = logreg.predict_proba(X_test)[:, 1]

print(f"Logistic Regression -> Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}, "
      f"ROC-AUC: {roc_auc_score(y_test, y_proba_lr):.4f}, "
      f"F1-score: {f1_score(y_test, y_pred_lr):.4f}")
joblib.dump(logreg, MODELS_DIR / "logistic_regression_smote.pkl")

# -------------------------
# Decision Tree
# -------------------------
print("\nTraining Decision Tree...")
dtree = DecisionTreeClassifier(max_depth=6, random_state=42)
dtree.fit(X_train_res, y_train_res)

y_pred_dt = dtree.predict(X_test)
y_proba_dt = dtree.predict_proba(X_test)[:, 1]

print(f"Decision Tree -> Accuracy: {accuracy_score(y_test, y_pred_dt):.4f}, "
      f"ROC-AUC: {roc_auc_score(y_test, y_proba_dt):.4f}, "
      f"F1-score: {f1_score(y_test, y_pred_dt):.4f}")
joblib.dump(dtree, MODELS_DIR / "decision_tree_smote.pkl")

# -------------------------
# Random Forest
# -------------------------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train_res, y_train_res)

y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

print(f"Random Forest -> Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}, "
      f"ROC-AUC: {roc_auc_score(y_test, y_proba_rf):.4f}, "
      f"F1-score: {f1_score(y_test, y_pred_rf):.4f}")
joblib.dump(rf, MODELS_DIR / "random_forest_smote.pkl")

print("\nTraining complete! All models saved to models/")
