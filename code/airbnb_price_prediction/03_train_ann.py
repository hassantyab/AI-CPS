import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------
# Load training data
# --------------------
df = pd.read_csv("../../data/airbnb-berlin/processed/training_data.csv")

X = df.drop(columns=["price"])
y = df["price"]

# --------------------
# Scale features
# --------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

with open("ann_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# --------------------
# Train / validation split
# --------------------
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# --------------------
# Build ANN
# --------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse"
)

# --------------------
# Train model
# --------------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    verbose=1
)

# --------------------
# Save model
# --------------------
model.save("currentAiSolution.h5")

# --------------------
# Create plots
# --------------------
plt.figure()
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.legend()
plt.title("ANN Training vs Validation Loss")
plt.savefig("ann_loss.png")

# --------------------
# Prediction scatter
# --------------------
y_pred = model.predict(X_val).flatten()

plt.figure()
plt.scatter(y_val, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("ANN Prediction Scatter")
plt.savefig("ann_prediction_scatter.png")

# --------------------
# Residuals
# --------------------
residuals = y_val - y_pred

plt.figure()
plt.scatter(y_pred, residuals)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Price")
plt.ylabel("Residual")
plt.title("ANN Residual Plot")
plt.savefig("ann_residuals.png")

print("✅ ANN training complete. Model and plots saved.")
