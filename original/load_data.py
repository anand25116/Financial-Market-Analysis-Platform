import pandas as pd

# Path to your raw data
file_path = "raw/LC_loans_granting_model_dataset.csv"

# Load dataset
df = pd.read_csv(file_path)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("First few rows:")
print(df.head())
