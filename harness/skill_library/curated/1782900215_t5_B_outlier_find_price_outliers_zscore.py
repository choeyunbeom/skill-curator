
import pandas as pd
import numpy as np

def find_price_outliers_zscore(file_path, threshold=3):
    """Finds outliers in the Price column of a CSV file using the Z-score method.

    Args:
        file_path (str): The path to the CSV file.
        threshold (float): The Z-score threshold for identifying outliers. Defaults to 3.

    Returns:
        pandas.DataFrame: A DataFrame containing the rows identified as outliers.
    """
    try:
        df = pd.read_csv(file_path)
        if 'Price' not in df.columns:
            raise ValueError("CSV file must contain a 'Price' column.")
        
        # Calculate Z-scores for the Price column
        df['Price_ZScore'] = np.abs( (df['Price'] - df['Price'].mean()) / df['Price'].std() )
        
        # Identify outliers
        outliers = df[df['Price_ZScore'] > threshold]
        return outliers
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None
    except ValueError as ve:
        print(f"Error: {ve}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None
