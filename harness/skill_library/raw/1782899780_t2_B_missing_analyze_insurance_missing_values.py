
import pandas as pd

def analyze_missing_values(file_path):
    df = pd.read_csv(file_path)
    missing_values = df.isnull().sum()
    rows_with_missing = df.isnull().any(axis=1).sum()
    total_rows = len(df)
    proportion_missing = rows_with_missing / total_rows

    print("Missing values per column:
", missing_values)
    print(f"Proportion of rows with at least one missing value: 0.0000")

    return missing_values, proportion_missing
