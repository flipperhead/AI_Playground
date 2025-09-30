# explore_data.py
# Goal: practice loading and visualizing data

import pandas as pd
import matplotlib.pyplot as plt

# 1. Load CSV into a DataFrame (like a smart Excel sheet in Python)
data = pd.read_csv("sample_data.csv")

# 2. Show the first few rows
print("Preview of data:")
print(data.head())

# 3. Summary statistics
print("\nSummary statistics:")
print(data.describe())

# 4. Plot temperature vs visitors
plt.plot(data["temperature"], data["visitors"], marker="o")
plt.xlabel("Temperature (°F)")
plt.ylabel("Number of Visitors")
plt.title("Park Visitors vs. Temperature")
plt.grid(True)
plt.show()
