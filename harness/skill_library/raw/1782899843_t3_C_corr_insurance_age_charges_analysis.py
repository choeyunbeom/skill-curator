
import pandas as pd

def analyze_age_charges_correlation(file_path):
    df = pd.read_csv(file_path)
    correlation = df['age'].corr(df['charges'])
    
    if abs(correlation) >= 0.7:
        relationship = "a strong linear relationship"
    elif abs(correlation) >= 0.4:
        relationship = "a moderate linear relationship"
    else:
        relationship = "a weak or no linear relationship"
        
    return correlation, relationship

# Example usage:
# file_path = "/Users/choeyunbeom/Desktop/thesis/InfiAgent/examples/DA-Agent/data/da-dev-tables/insurance.csv"
# corr, relation = analyze_age_charges_correlation(file_path)
# print(f"The correlation coefficient is: {corr}")
# print(f"There is {relation}.")
