import pandas as pd
import random
from pathlib import Path

# ----------------------------
# Parameters
# ----------------------------
n_rows = 500  # can increase later
states = ["CA","NY","TX","FL","PA","IL","NJ","OH","GA","NC","WA","MA","MI","VA","AZ"]
purposes = ["debt_consolidation","small_business","home_improvement","credit_card",
            "major_purchase","medical","car","wedding"]
emp_lengths = ["<1 year","1 year","2 years","3 years","4 years","5 years","6 years",
               "7 years","8 years","9 years","10+ years"]
home_ownerships = ["RENT","MORTGAGE","OWN"]

data = []

# ----------------------------
# Generate synthetic loans
# ----------------------------
for _ in range(n_rows):
    loan_amnt = random.randint(3000, 40000)
    revenue = random.randint(30000, 200000)
    dti_n = round(random.uniform(5, 40), 2)
    fico_n = random.randint(650, 850)
    experience_c = random.randint(1, 30)
    emp_length = random.choice(emp_lengths)
    purpose = random.choice(purposes)
    home_ownership_n = random.choice(home_ownerships)
    addr_state = random.choice(states)
    issue_year = random.randint(2010, 2015)
    issue_month = random.randint(1, 12)
    
    # simple synthetic default rule
    Default = 1 if (dti_n > 25 and fico_n < 700 and revenue < 60000) else 0
    
    data.append([loan_amnt,revenue,dti_n,fico_n,experience_c,emp_length,
                 purpose,home_ownership_n,addr_state,issue_year,issue_month,Default])

# ----------------------------
# Create DataFrame
# ----------------------------
df = pd.DataFrame(data, columns=[
    "loan_amnt","revenue","dti_n","fico_n","experience_c","emp_length",
    "purpose","home_ownership_n","addr_state","issue_year","issue_month","Default"
])

# ----------------------------
# Ensure folder exists and save CSV
# ----------------------------
output_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "full_loans.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)  # create folder if missing

df.to_csv(output_path, index=False)
print(f"✅ full_loans.csv created with {len(df)} rows at {output_path}")
