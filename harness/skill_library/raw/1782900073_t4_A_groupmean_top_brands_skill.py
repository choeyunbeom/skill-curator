
import pandas as pd

def get_top_5_brands_by_stock(csv_path):
    df = pd.read_csv(csv_path)
    average_stock_per_brand = df.groupby("Brand")["Stock"].mean()
    top_5_brands = average_stock_per_brand.nlargest(5)
    return top_5_brands

# Example usage:
# csv_file = "/Users/choeyunbeom/Desktop/thesis/data/products-100.csv"
# top_brands = get_top_5_brands_by_stock(csv_file)
# print(top_brands)
