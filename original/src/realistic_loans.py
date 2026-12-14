# src/realistic_loans.py
import pandas as pd
import numpy as np

# -------------------------
# Settings
# -------------------------
np.random.seed(42)  # for reproducibility
n = 1200  # number of loans

# -------------------------
# Numeric features
# -------------------------
loan_amnt = np.random.randint(3000, 50000, size=n)                   # Loan amount
revenue = np.random.randint(30000, 1500000, size=n)                 # Borrower revenue
dti_n = np.round(np.random.normal(20, 7, size=n), 1)                # Debt-to-income ratio (~10-35)
fico_n = np.random.randint(600, 850, size=n)                        # Credit score
experience_c = np.random.randint(0, 40, size=n)                     # Experience in years

# Corrected emp_length probabilities (sum = 1)
emp_length_values = np.arange(0, 11)
emp_length_probs = np.array([0.05,0.05,0.09,0.09,0.09,0.09,0.09,0.09,0.09,0.09,0.13])
emp_length_probs = emp_length_probs / emp_length_probs.sum()  # normalize
emp_length = np.random.choice(emp_length_values, size=n, p=emp_length_probs)

# -------------------------
# Dates
# -------------------------
years = np.random.randint(2005, 2024, size=n)
months = np.random.randint(1, 13, size=n)
issue_d = [pd.to_datetime(f"{y}-{m}-01").strftime('%b-%Y') for y, m in zip(years, months)]

# -------------------------
# Categorical features
# -------------------------
purposes = [
    'debt_consolidation','home_improvement','credit_card','major_purchase',
    'small_business','car','wedding','medical','vacation','renewable_energy','other'
]
purpose = np.random.choice(purposes, size=n)

home_ownership = ['MORTGAGE','RENT','OWN']
home_ownership_n = np.random.choice(home_ownership, size=n, p=[0.5, 0.4, 0.1])

states = [
    'CA','NY','TX','FL','WA','IL','NJ','OH','MI','GA',
    'NC','VA','MA','PA','AZ','CO','OR','NV','UT'
]
addr_state = np.random.choice(states, size=n)

# -------------------------
# Target column (Default)
# -------------------------
# Probability of default depends on FICO and DTI
default_proba = np.clip(
    1 - (fico_n - 600)/250 + (dti_n - 20)/50 + np.random.normal(0, 0.05, n),
    0, 1
)
default = (default_proba > 0.5).astype(int)

# -------------------------
# Build DataFrame
# -------------------------
df = pd.DataFrame({
    'loan_amnt': loan_amnt,
    'revenue': revenue,
    'dti_n': dti_n,
    'fico_n': fico_n,
    'experience_c': experience_c,
    'emp_length': emp_length,
    'issue_d': issue_d,
    'purpose': purpose,
    'home_ownership_n': home_ownership_n,
    'addr_state': addr_state,
    'Default': default
})

# -------------------------
# Save CSV
# -------------------------
df.to_csv("processed/realistic_loans.csv", index=False)
print(f"Generated realistic_loans.csv with {n} rows")
