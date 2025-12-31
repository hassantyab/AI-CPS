import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import numpy as np

TRAIN_PATH = "../../data/airbnb-berlin/processed/training_data.csv"
TEST_PATH = "../../data/airbnb-berlin/processed/test_data.csv"
OUT_PATH = "../../learningBase/"

TARGET = "price"

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]
X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

model = tf.keras.Sequential([
    tf.keras.layers.Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(1)
])

model.compile(optimizer="adam", loss="mse")

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    verbose=0
)

model.save(OUT_PATH + "currentAiSolution.h5")

plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.legend()
plt.title("Training vs Validation Loss")
plt.savefig(OUT_PATH + "loss_curve.png")
plt.close()

preds = model.predict(X_test).flatten()

plt.scatter(y_test, preds)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.savefig(OUT_PATH + "prediction_scatter.png")
plt.close()

residuals = y_test - preds
plt.scatter(preds, residuals)
plt.axhline(0)
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.savefig(OUT_PATH + "residual_plot.png")
plt.close()

rmse = np.sqrt(mean_squared_error(y_test, preds))

with open(OUT_PATH + "training_log.txt", "w") as f:
    f.write(f"RMSE: {rmse}\n")

print("✅ ANN training completed")
