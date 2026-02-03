import pandas as pd
import pickle
import statsmodels.api as sm

MODEL_PATH = "/tmp/knowledgeBase/currentOlsSolution.pkl"
DATA_PATH = "/tmp/codeBase/activation_data.csv"

# Load data
data = pd.read_csv(DATA_PATH)

# Drop target column if present
if "price" in data.columns:
    data = data.drop(columns=["price"])

# IMPORTANT: add constant to match training
data = sm.add_constant(data, has_constant="add")

# Load model
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Predict
prediction = model.predict(data)[0]
print("OLS predicted price:", prediction)
