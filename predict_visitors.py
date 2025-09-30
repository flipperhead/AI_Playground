# predict_visitors.py
# Goal: Fit a simple linear regression model to predict "visitors" from "temperature"
# using your sample_data.csv, then visualize the fit.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# 1) Load data
data = pd.read_csv("sample_data.csv")
X = data[["temperature"]].values  # shape: (n_samples, 1)
y = data["visitors"].values       # shape: (n_samples,)

# 2) Fit a simple linear regression model: y ≈ a * temperature + b
model = LinearRegression()
model.fit(X, y)

# 3) Make predictions on the same X (tiny dataset; this is fine for "Hello World")
y_pred = model.predict(X)

# 4) Report basic metrics + the learned equation
slope = float(model.coef_[0])
intercept = float(model.intercept_)
r2 = r2_score(y, y_pred)
mae = mean_absolute_error(y, y_pred)

print("Learned model:")
print(f"  visitors ≈ {slope:.3f} * temperature + {intercept:.3f}")
print("\nGoodness-of-fit on this tiny dataset:")
print(f"  R^2 = {r2:.4f}   (1.0 is perfect)")
print(f"  MAE = {mae:.3f} visitors")

# 5) Try a prediction at a specific temperature (edit this number to play)
temp_example = 68
pred_example = model.predict(np.array([[temp_example]])).item()
print(f"\nEstimated visitors at {temp_example}°F: {pred_example:.1f}")

# 6) Plot: data points + fitted regression line
plt.scatter(data["temperature"], data["visitors"], marker="o", label="Actual")
# Build a smooth line across the temperature range
x_line = np.linspace(data["temperature"].min(), data["temperature"].max(), 100).reshape(-1, 1)
y_line = model.predict(x_line)
plt.plot(x_line, y_line, label="Fitted line")

plt.xlabel("Temperature (°F)")
plt.ylabel("Number of Visitors")
plt.title("Linear Regression: Visitors vs. Temperature")
plt.grid(True)
plt.legend()
plt.show()
