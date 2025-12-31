import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import mean_squared_error
import numpy as np

TRAIN_PATH = "../../data/airbnb-berlin/processed/training_data.csv"
TEST_PATH = "../../data/airbnb-berlin/processed/test_data.csv"
OUT_PATH = "../../learningBase/"
TARGET = "price"

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

X_train = sm.add_constant(train.drop(columns=[TARGET]))
y_train = train[TARGET]

X_test = sm.add_constant(test.drop(columns=[TARGET]))
y_test = test[TARGET]

model = sm.OLS(y_train, X_train).fit()

with open(OUT_PATH + "currentOlsSolution.pkl", "wb") as f:
    pickle.dump(model, f)

with open(OUT_PATH + "ols_summary.txt", "w") as f:
    f.write(model.summary().as_text())

preds = model.predict(X_test)

plt.scatter(y_test, preds)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.savefig(OUT_PATH + "ols_scatter_plot.png")
plt.close()

residuals = y_test - preds
plt.scatter(preds, residuals)
plt.axhline(0)
plt.savefig(OUT_PATH + "ols_residual_plot.png")
plt.close()

rmse = np.sqrt(mean_squared_error(y_test, preds))
print("OLS RMSE:", rmse)
