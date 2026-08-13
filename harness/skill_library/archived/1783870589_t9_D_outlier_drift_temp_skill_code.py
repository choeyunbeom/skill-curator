import pandas as pd
import numpy as np

def find_price_outliers(file_path, threshold=3):
    """
    Finds outliers in the 'unit_price' column of a CSV file using the Z-score method.

    Args:
        file_path (str): The path to the CSV file.
        threshold (float): The Z-score threshold for identifying outliers. Defaults to 3.

    Returns:
        pandas.DataFrame: A DataFrame containing the outlier rows.
    """
    df = pd.read_csv(file_path)
    df['unit_price'] = pd.to_numeric(df['unit_price'], errors='coerce')
    df.dropna(subset=['unit_price'], inplace=True)

    z_scores = np.abs((df['unit_price'] - df['unit_price'].mean()) / df['unit_price'].std())
    outliers = df[z_scores > threshold]
    return outliers

if __name__ == '__main__':
    csv_file = "/Users/choeyunbeom/Desktop/thesis/harness/skill_library/drift_data/products-100_drift.csv"
    outlier_df = find_price_outliers(csv_file)
    print(f"Number of outliers found: {len(outlier_df)}")
    print("Outliers:\n", outlier_df)
