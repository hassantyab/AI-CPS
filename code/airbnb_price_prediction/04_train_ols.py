import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import pickle

# --------------------
# Load training data
# --------------------
df = pd.read_csv("../../data/airbnb-berlin/processed/training_data.csv")

X = df.drop(columns=["price"])
y = df["price"]

# Add intercept
X = sm.add_constant(X)

# --------------------
# Train OLS
# --------------------
model = sm.OLS(y, X).fit()

# --------------------
# Save model
# --------------------
with open("currentOlsSolution.pkl", "wb") as f:
    pickle.dump(model, f)

# --------------------
# Predictions
# --------------------
y_pred = model.predict(X)

# --------------------
# Scatter plot
# --------------------
plt.figure()
plt.scatter(y, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("OLS Prediction Scatter")
plt.savefig("ols_prediction_scatter.png")

# --------------------
# Residuals
# --------------------
residuals = y - y_pred

plt.figure()
plt.scatter(y_pred, residuals)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Price")
plt.ylabel("Residual")
plt.title("OLS Residual Plot")
plt.savefig("ols_residuals.png")

print("✅ OLS training complete. Model and plots saved.")
