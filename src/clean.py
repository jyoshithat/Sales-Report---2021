import pandas as pd

print("=" * 50)
print("DATA CLEANING")
print("=" * 50)

df = pd.read_csv(
    "data/Amazon Sales FY2020-21.csv",
    dtype={"order_id": str},
    low_memory=False
)

print("Original Shape:", df.shape)

# Convert date columns
df["order_date"] = pd.to_datetime(
    df["order_date"],
    dayfirst=True,
    errors="coerce"
)

df["Sign in date"] = pd.to_datetime(
    df["Sign in date"],
    dayfirst=False,
    errors="coerce"
)

# Drop unnecessary personal information
drop_cols = [
    "Name Prefix",
    "First Name",
    "Middle Initial",
    "Last Name",
    "full_name",
    "E Mail",
    "Phone No. ",
    "User Name"
]

df.drop(columns=drop_cols, inplace=True)

print("Final Shape:", df.shape)

df.to_csv("output/cleaned_sales.csv", index=False)

print("✓ Cleaned dataset saved")
print("✓ Shape:", df.shape)