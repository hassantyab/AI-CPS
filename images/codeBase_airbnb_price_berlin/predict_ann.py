import pandas as pd
import tensorflow as tf
import pickle

MODEL_PATH = "/tmp/knowledgeBase/currentAiSolution.h5"
DATA_PATH = "/tmp/codeBase/activation_data.csv"

# Load data
data = pd.read_csv(DATA_PATH)

# Drop target column if present (IMPORTANT)
if "price" in data.columns:
    data = data.drop(columns=["price"])

# Load model with explicit loss deserialization
model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={"mse": tf.keras.losses.MeanSquaredError()}
)
with open("/tmp/knowledgeBase/ann_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Predict
data_scaled = scaler.transform(data)
prediction = model.predict(data_scaled)[0][0]

print("ANN predicted price:", prediction)
