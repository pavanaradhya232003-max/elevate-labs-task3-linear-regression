import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Import and preprocess the dataset
# Replace 'Housing.csv' with your actual dataset path
df = pd.read_csv("Housing.csv")

# Inspect basic info and handle missing values if present
print(df.head())
print("\nMissing values:\n", df.isnull().sum())
df = df.dropna()

# Encode binary categorical columns (e.g., yes/no -> 1/0) if present in your dataset
binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
for col in binary_cols:
    if col in df.columns and df[col].dtype == "object":
        df[col] = df[col].map({"yes": 1, "no": 0})

# One-hot encode remaining categorical columns (e.g., furnishingstatus)
cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
if cat_cols:
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# ---------------------------------------------------------
# Part A: Simple Linear Regression (e.g., area -> price)
# ---------------------------------------------------------
target_col = "price"          # Change to your target column name
simple_feature = "area"       # Change to your primary numerical predictor

X_simple = df[[simple_feature]]
y = df[target_col]

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)

y_pred_s = simple_model.predict(X_test_s)

print("\n--- Simple Linear Regression ---")
print(f"Intercept (b0): {simple_model.intercept_:.4f}")
print(f"Slope ({simple_feature}): {simple_model.coef_[0]:.4f}")
print(f"MAE : {mean_absolute_error(y_test_s, y_pred_s):.4f}")
print(f"MSE : {mean_squared_error(y_test_s, y_pred_s):.4f}")
print(f"R^2 : {r2_score(y_test_s, y_pred_s):.4f}")

# 5. Plot regression line for Simple Linear Regression
plt.figure(figsize=(8, 5))
plt.scatter(X_test_s, y_test_s, alpha=0.6, label="Actual Data")

# Sort test X for a clean regression line
sort_idx = np.argsort(X_test_s[simple_feature].values)
x_sorted = X_test_s.iloc[sort_idx]
y_sorted_pred = y_pred_s[sort_idx]

plt.plot(x_sorted, y_sorted_pred, color="red", linewidth=2, label="Regression Line")
plt.title(f"Simple Linear Regression: {target_col} vs {simple_feature}")
plt.xlabel(simple_feature)
plt.ylabel(target_col)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("simple_regression_plot.png", dpi=150)
plt.show()

# ---------------------------------------------------------
# Part B: Multiple Linear Regression (all features)
# ---------------------------------------------------------
X_multi = df.drop(columns=[target_col])

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
    X_multi, y, test_size=0.2, random_state=42
)

multi_model = LinearRegression()
multi_model.fit(X_train_m, y_train_m)

y_pred_m = multi_model.predict(X_test_m)

print("\n--- Multiple Linear Regression ---")
print(f"Intercept (b0): {multi_model.intercept_:.4f}")
coef_df = pd.DataFrame({
    "Feature": X_multi.columns,
    "Coefficient": multi_model.coef_
})
print(coef_df.to_string(index=False))
print(f"\nMAE : {mean_absolute_error(y_test_m, y_pred_m):.4f}")
print(f"MSE : {mean_squared_error(y_test_m, y_pred_m):.4f}")
print(f"R^2 : {r2_score(y_test_m, y_pred_m):.4f}")