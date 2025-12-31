import pandas as pd
import tensorflow as tf

MODEL_PATH = "/tmp/knowledgeBase/currentAiSolution.h5"
DATA_PATH = "/tmp/activationBase/activation_data.csv"

data = pd.read_csv(DATA_PATH)
model = tf.keras.models.load_model(MODEL_PATH)

prediction = model.predict(data)[0][0]
print("Predicted price:", prediction)
