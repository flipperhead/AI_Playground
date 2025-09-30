# predict_visitors_split.py
# Train a linear regression using TWO features: [temperature, day]
# Use a proper train/test split and report test-set metrics.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# 1) Load data
data = pd.read_csv("sample_data.csv")

# Features (X) and target (y)
X = data[["temperature", "day"]].values   # two columns -> shape (n, 2)
y = data["visitors"].values               # target -> shape (n,)

# 2) Train/test split (30% test is common)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)

# 3) Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 4) Evaluate on test set
y_pred_test = model.predict(X_test)
r2 = r2_score(y_test, y_pred_test)
mae = mean_absolute_error(y_test, y_pred_test)

# Coefficients: visitors ≈ a*temperature + b*day + c
a_temp, b_day = model.coef_
c_intercept = model.intercept_

print("Learned equation on TRAIN data:")
print(f"  visitors ≈ {a_temp:.3f} * temperature + {b_day:.3f} * day + {c_intercept:.3f}")

print("\nTest-set performance (hold-out data not seen during training):")
print(f"  R^2  = {r2:.4f}   (1.0 is perfect)")
print(f"  MAE  = {mae:.2f} visitors")

# 5) Try a prediction at a specific temperature & day
temp_example = 68
day_example = 21
pred_example = model.predict(np.array([[temp_example, day_example]])).item()
print(f"\nEstimated visitors at {temp_example}°F on day {day_example}: {pred_example:.1f}")

# 6) Diagnostic plot: Actual vs. Predicted (test set)
plt.scatter(y_test, y_pred_test, marker="o", label="Test points")
min_val = min(y_test.min(), y_pred_test.min())
max_val = max(y_test.max(), y_pred_test.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", label="Ideal: y = x")

plt.xlabel("Actual visitors (test)")
plt.ylabel("Predicted visitors (test)")
plt.title("Actual vs Predicted (Test Set)")
plt.grid(True)
plt.legend()
plt.show()
