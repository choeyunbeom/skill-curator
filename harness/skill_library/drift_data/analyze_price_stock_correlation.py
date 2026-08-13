
import pandas as pd

def analyze_price_stock_correlation(file_path):
    df = pd.read_csv(file_path)
    price_col = 'unit_price'
    stock_col = 'stock_qty'

    if price_col in df.columns and stock_col in df.columns:
        correlation = df[price_col].corr(df[stock_col])
        
        interpretation = ""
        if correlation > 0.7:
            interpretation = "Strong positive correlation: As Price increases, Stock tends to increase."
        elif correlation > 0.3:
            interpretation = "Moderate positive correlation: As Price increases, Stock tends to increase, but not strongly."
        elif correlation > -0.3:
            interpretation = "Weak or no linear correlation: Price and Stock have little to no linear relationship."
        elif correlation > -0.7:
            interpretation = "Moderate negative correlation: As Price increases, Stock tends to decrease, but not strongly."
        else:
            interpretation = "Strong negative correlation: As Price increases, Stock tends to decrease significantly."
            
        return correlation, interpretation
    else:
        return None, f'Error: Columns 'unit_price' or 'stock_qty' not found in the CSV file.'

# Example usage:
# file_path = "/Users/choeyunbeom/Desktop/thesis/harness/skill_library/drift_data/products-100_drift.csv"
# correlation, interpretation = analyze_price_stock_correlation(file_path)
# print(f"Correlation Coefficient: -0.022768857437636285")
# print(f"Interpretation: Weak or no linear correlation: Price and Stock have little to no linear relationship.")
