import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 50)
print("SALES AMOUNT MODEL TRAINING")
print("=" * 50)

# --------------------------------------------------
# Load Feature Engineered Dataset
# --------------------------------------------------
df = pd.read_csv("output/feature_engineered.csv")

print("Dataset Shape:", df.shape)

# --------------------------------------------------
# Target Variable
# --------------------------------------------------
target = "total"

# --------------------------------------------------
# Remove Data Leakage Columns
# --------------------------------------------------
drop_columns = [
    "total",            # target
    "effective_price"   # derived from total
]

existing_columns = [
    col for col in drop_columns
    if col in df.columns
]

X = df.drop(columns=existing_columns)
y = df[target]

print("\nTarget Column:", target)
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

# --------------------------------------------------
# Train Test Split
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# --------------------------------------------------
# Train Model
# --------------------------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Model...")
model.fit(X_train, y_train)

# --------------------------------------------------
# Predictions
# --------------------------------------------------
y_pred = model.predict(X_test)

# --------------------------------------------------
# Evaluation
# --------------------------------------------------
mae = mean_absolute_error(y_test, y_pred)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

r2 = r2_score(
    y_test,
    y_pred
)

print("\nMODEL PERFORMANCE")
print("-" * 30)
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R²  :", round(r2, 4))

# --------------------------------------------------
# Save Predictions
# --------------------------------------------------
predictions_df = pd.DataFrame({
    "Actual_Sales": y_test,
    "Predicted_Sales": y_pred,
    "Difference": y_test - y_pred
})

predictions_df.to_csv(
    "output/predictions.csv",
    index=False
)

print("\n✓ Predictions Saved")
print("✓ output/predictions.csv")

# --------------------------------------------------
# Feature List Save
# --------------------------------------------------
joblib.dump(
    X.columns.tolist(),
    "output/model_features.pkl"
)

print("✓ Features Saved")
print("✓ output/model_features.pkl")

# --------------------------------------------------
# Save Model
# --------------------------------------------------
joblib.dump(
    model,
    "output/sales_model.pkl"
)

print("\n✓ Model Saved")
print("✓ output/sales_model.pkl")

print("\nTraining Completed Successfully!")