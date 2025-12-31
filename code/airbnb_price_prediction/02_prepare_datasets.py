import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import os

RAW_PATH = "../../data/airbnb-berlin/raw/listings.csv"
OUT_PATH = "../../data/airbnb-berlin/processed/"

TARGET = "price"

FEATURES = [
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "room_type",
    "neighbourhood"
]

def main():
    os.makedirs(OUT_PATH, exist_ok=True)

    df = pd.read_csv(RAW_PATH)

    # Select columns
    df = df[FEATURES + [TARGET]].dropna()

    # Clean price
    df["price"] = (
        df["price"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )

    # Remove invalid prices
    df = df[df["price"] > 0]

    # One-hot encode categoricals
    df = pd.get_dummies(df, columns=["room_type", "neighbourhood"], drop_first=True)

    # Normalize numeric features
    scaler = MinMaxScaler()
    X = df.drop(columns=[TARGET])
    df[X.columns] = scaler.fit_transform(X)

    # Save full dataset
    df.to_csv(OUT_PATH + "joint_data_collection.csv", index=False)

    # Split
    train, test = train_test_split(df, test_size=0.2, random_state=42)

    train.to_csv(OUT_PATH + "training_data.csv", index=False)
    test.to_csv(OUT_PATH + "test_data.csv", index=False)

    # Activation data
    test.sample(1, random_state=42).to_csv(
        OUT_PATH + "activation_data.csv", index=False
    )

    print("✅ Data preparation completed")
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)

if __name__ == "__main__":
    main()