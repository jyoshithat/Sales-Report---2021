import pandas as pd

df = pd.read_csv(
    "data/Amazon Sales FY2020-21.csv",
    dtype={"order_id": str},
    low_memory=False
)

print("Shape:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nInfo:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicates:")
print(df.duplicated().sum())

print("\nStatistics:")
print(df.describe())