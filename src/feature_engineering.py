import pandas as pd
from sklearn.preprocessing import LabelEncoder

print("=" * 50)
print("FEATURE ENGINEERING")
print("=" * 50)

# --------------------------------------------------
# Load cleaned dataset
# --------------------------------------------------
df = pd.read_csv(
    "output/cleaned_sales.csv",
    dtype={"order_id": str},
    low_memory=False
)

print("Original Shape:", df.shape)

# --------------------------------------------------
# Convert Date Columns
# --------------------------------------------------
df["order_date"] = pd.to_datetime(
    df["order_date"],
    errors="coerce"
)

df["Sign in date"] = pd.to_datetime(
    df["Sign in date"],
    errors="coerce"
)

# --------------------------------------------------
# Date Features
# --------------------------------------------------
df["day"] = df["order_date"].dt.day
df["month_num"] = df["order_date"].dt.month
df["weekday"] = df["order_date"].dt.dayofweek
df["quarter"] = df["order_date"].dt.quarter
df["week_of_year"] = df["order_date"].dt.isocalendar().week.astype(int)

# --------------------------------------------------
# Customer Tenure
# --------------------------------------------------
df["customer_tenure_days"] = (
    df["order_date"] - df["Sign in date"]
).dt.days

df["customer_tenure_days"] = (
    df["customer_tenure_days"]
    .fillna(0)
    .clip(lower=0)
)

# --------------------------------------------------
# Discount Features
# --------------------------------------------------
df["discount_ratio"] = (
    df["discount_amount"] / (df["value"] + 1)
)

df["effective_price"] = (
    df["total"] / df["qty_ordered"]
)

df["effective_price"] = (
    df["effective_price"]
    .replace([float("inf"), -float("inf")], 0)
    .fillna(0)
)

# --------------------------------------------------
# Encode Categorical Columns
# --------------------------------------------------
categorical_columns = [
    "status",
    "category",
    "payment_method",
    "bi_st",
    "Gender",
    "City",
    "State",
    "Region",
    "month"
]

for col in categorical_columns:
    if col in df.columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col].astype(str))

# --------------------------------------------------
# Drop Unnecessary Columns
# --------------------------------------------------
drop_columns = [
    "order_id",
    "item_id",
    "sku",
    "cust_id",
    "ref_num",
    "Place Name",
    "County"
]

df.drop(
    columns=drop_columns,
    inplace=True,
    errors="ignore"
)

# --------------------------------------------------
# Drop Original Date Columns
# --------------------------------------------------
df.drop(
    columns=["order_date", "Sign in date"],
    inplace=True,
    errors="ignore"
)

# --------------------------------------------------
# Check Remaining Object Columns
# --------------------------------------------------
remaining_objects = df.select_dtypes(
    include=["object", "string"]
).columns.tolist()

print("\nRemaining Object Columns:")
print(remaining_objects)

print("\nFinal Shape:", df.shape)

# --------------------------------------------------
# Save Feature Engineered Dataset
# --------------------------------------------------
df.to_csv(
    "output/feature_engineered.csv",
    index=False
)

print("\n✓ Feature Engineering Completed")
print("✓ Saved as output/feature_engineered.csv")

print("\nDataset Info:")
print(df.info())

print("\nDataset Preview:")
print(df.head())