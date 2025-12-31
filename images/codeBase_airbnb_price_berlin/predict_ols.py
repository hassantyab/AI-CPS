import pandas as pd
import pickle
import statsmodels.api as sm

MODEL_PATH = "/tmp/knowledgeBase/currentOlsSolution.pkl"
DATA_PATH = "/tmp/activationBase/activation_data.csv"

data = pd.read_csv(DATA_PATH)
data = sm.add_constant(data)

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

prediction = model.predict(data)[0]
print("Predicted price:", prediction)
