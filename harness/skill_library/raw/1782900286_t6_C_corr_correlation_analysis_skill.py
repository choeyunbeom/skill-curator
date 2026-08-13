
def analyze_price_stock_correlation(filepath):
    import pandas as pd
    df = pd.read_csv(filepath)
    price = df['Price']
    stock = df['Stock']
    correlation = price.corr(stock)
    
    interpretation = ""
    if correlation > 0.7:
        interpretation = "Strong positive correlation"
    elif correlation > 0.3:
        interpretation = "Moderate positive correlation"
    elif correlation > -0.3:
        interpretation = "Weak or no correlation"
    elif correlation > -0.7:
        interpretation = "Moderate negative correlation"
    else:
        interpretation = "Strong negative correlation"
        
    return correlation, interpretation

# Example usage:
# file_path = "/Users/choeyunbeom/Desktop/thesis/data/products-100.csv"
# corr, interp = analyze_price_stock_correlation(file_path)
# print(f"Correlation Coefficient: {corr:.2f}")
# print(f"Interpretation: {interp}")
