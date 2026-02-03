FROM python:3.9-slim

WORKDIR /tmp/codeBase

RUN pip install --no-cache-dir pandas tensorflow statsmodels scikit-learn

COPY activation_data.csv .
COPY predict_ann.py .
COPY predict_ols.py .
COPY Readme.md .
