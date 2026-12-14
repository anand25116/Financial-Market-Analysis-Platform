# app.py
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import re
import numpy as np
import matplotlib.ticker as mtick

# -------------------------
# Load pre-trained model and preprocessor
# -------------------------
@st.cache_resource
def load_model():
    model = joblib.load("models/random_forest_smote.pkl")
    preprocessor = joblib.load("models/preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_model()

# -------------------------
# Helper functions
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

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")
st.title("💳 Credit Risk Prediction Dashboard")

uploaded_file = st.file_uploader("📂 Upload new_loans.csv", type="csv")

if uploaded_file:
    # Load data
    df_new = pd.read_csv(uploaded_file)
    st.write("### Raw Data Preview", df_new.head())

    # Preprocess
    if "emp_length" in df_new.columns:
        df_new['emp_length'] = df_new['emp_length'].apply(parse_emp_length)

    if "issue_d" in df_new.columns:
        df_new['issue_d'] = pd.to_datetime(df_new['issue_d'], format='%b-%Y', errors='coerce')
        df_new['issue_year'] = df_new['issue_d'].dt.year
        df_new['issue_month'] = df_new['issue_d'].dt.month
        df_new = df_new.drop(columns=['issue_d'])

    numeric_features = ["loan_amnt", "revenue", "dti_n", "fico_n", "experience_c", "emp_length", "issue_year", "issue_month"]
    categorical_features = ["purpose", "home_ownership_n", "addr_state"]

    X_new = df_new[numeric_features + categorical_features]
    X_new_processed = preprocessor.transform(X_new)

    # Predict
    proba = model.predict_proba(X_new_processed)[:, 1]
    df_new["default_proba"] = proba
    df_new["predicted_default"] = (proba > 0.5).astype(int)

    st.success("✅ Predictions complete!")
    st.write("### Predictions Preview")
    st.dataframe(df_new.head())

    sns.set(style="whitegrid")

    # -------------------------
    # 1. Default probability distribution
    # -------------------------
    st.subheader("📊 Default Probability Distribution")
    fig, ax = plt.subplots(figsize=(8,4))
    sns.histplot(df_new['default_proba'], bins=30, kde=True, color='skyblue', ax=ax)
    ax.set_title("Default Probability Distribution")
    st.pyplot(fig)
    
    st.markdown("""
    **Explanation:**
    - Shows how predicted default probabilities are distributed across loans.
    - If most loans are near 0, the portfolio is generally low risk.
    - A cluster near 1 indicates high-risk loans.
    - Useful for portfolio risk assessment and identifying concentration of risk.
    """)

    # -------------------------
    # 2. FICO score vs predicted default
    # -------------------------
    st.subheader("🔎 FICO Score by Predicted Default")
    fig, ax = plt.subplots(figsize=(8,4))
    sns.boxplot(x='predicted_default', y='fico_n', data=df_new, ax=ax)
    ax.set_title("FICO Score by Predicted Default")
    st.pyplot(fig)
    
    st.markdown("""
    **Explanation:**
    - Compares credit scores for loans predicted as safe (0) vs risky (1).
    - Typically, risky loans have lower FICO scores.
    - Validates that the model correlates predicted defaults with known risk indicators.
    - Helps understand if creditworthiness aligns with model predictions.
    """)

    # -------------------------
    # 3. Loan amount vs default probability
    # -------------------------
    st.subheader("💰 Loan Amount vs Default Probability")
    fig, ax = plt.subplots(figsize=(8,4))
    sns.scatterplot(x='loan_amnt', y='default_proba', hue='predicted_default', data=df_new, alpha=0.6, ax=ax)
    ax.set_title("Loan Amount vs Default Probability")
    st.pyplot(fig)
    
    st.markdown("""
    **Explanation:**
    - Each point represents a loan; X-axis is loan amount, Y-axis is predicted default probability.
    - Red points = high risk, blue points = low risk.
    - Shows if larger loans tend to be riskier.
    - Useful for credit analysts to identify loans that need close monitoring.
    """)

    # -------------------------
    # 4. Feature Importances
    # -------------------------
    st.subheader("⭐ Top Feature Importances (Random Forest)")
    feature_names = numeric_features + list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))
    importances = model.feature_importances_
    feat_imp_df = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values(by='importance', ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(8,6))
    sns.barplot(x='importance', y='feature', data=feat_imp_df, palette='viridis', ax=ax)
    ax.set_title("Top 20 Feature Importances")
    st.pyplot(fig)
    
    st.markdown("""
    **Explanation:**
    - Shows which features the Random Forest model relies on most.
    - Higher importance = stronger influence on default predictions.
    - Helps analysts understand model behavior and justify decisions.
    - Example: `fico_n` or `dti_n` being high indicates these are key drivers of credit risk.
    """)
    


    # -------------------------
    # Download predictions
    # -------------------------
    st.download_button(
        label="⬇️ Download Predictions CSV",
        data=df_new.to_csv(index=False).encode("utf-8"),
        file_name="new_loans_predictions.csv",
        mime="text/csv"
    )
else:
    st.info("Upload a CSV to enable predictions and download.")
