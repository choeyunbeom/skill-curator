
import pandas as pd

def analyze_insurance_drift(file_path):
    df = pd.read_csv(file_path)
    correlation_matrix = df.corr(numeric_only=True)
    correlation_age_charges = correlation_matrix.loc["Age", "charges_usd"]
    
    if abs(correlation_age_charges) >= 0.7:
        relationship = "a strong linear relationship"
    elif abs(correlation_age_charges) >= 0.3:
        relationship = "a moderate linear relationship"
    else:
        relationship = "a weak or no linear relationship"
        
    return f"The correlation coefficient between Age and Charges is: {correlation_age_charges:.4f}.
There is {relationship} between Age and Charges."

# Example usage:
# file_path = "/Users/choeyunbeom/Desktop/thesis/harness/skill_library/drift_data/insurance_drift.csv"
# print(analyze_insurance_drift(file_path))
