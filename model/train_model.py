
from pathlib import Path
import argparse
import re
import math

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "processedDataBase" / "model_datasets"
MODEL_DIR = ROOT / "trained_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def slugify(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)

    args = parser.parse_args()

    name = f"{slugify(args.crop)}_{slugify(args.season)}"

    data_file = DATA_DIR / f"{name}.csv"

    if not data_file.exists():
        raise FileNotFoundError(
            f"{data_file} not found. Run prepare_dataset.py first."
        )

    df = pd.read_csv(data_file)

    if len(df) < 8:
        raise ValueError(
            f"Only {len(df)} observations. "
            "At least 8 are required for this initial experiment."
        )

    X = df[["Rainfall_Deficit_pct"]]
    y = df["Yield_tonnes_per_ha"]

    # Chronological split: latest 20% is the test set
    test_size = max(2, math.ceil(len(df) * 0.20))
    split_index = len(df) - test_size

    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]

    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    if len(X_train) < 5:
        raise ValueError("Not enough training observations.")

    model = LinearRegression()
    model.fit(X_train, y_train)

    # Training residuals
    train_predictions = model.predict(X_train)
    residuals = y_train.to_numpy() - train_predictions

    # Residual standard error, with 2 fitted parameters:
    # intercept and slope.
    degrees_of_freedom = len(residuals) - 2

    if degrees_of_freedom <= 0:
        raise ValueError("Insufficient degrees of freedom to estimate sigma.")

    sigma = float(
        np.sqrt(np.sum(residuals ** 2) / degrees_of_freedom)
    )

    # Test predictions are saved for evaluation
    test_predictions = model.predict(X_test)

    test_output = df.iloc[split_index:].copy()
    test_output["Predicted_Yield"] = test_predictions

    test_file = MODEL_DIR / f"{name}_test_predictions.csv"
    test_output.to_csv(test_file, index=False)

    # Save model and metadata
    bundle = {
        "model": model,
        "sigma": sigma,
        "crop": args.crop,
        "season": args.season,
        "feature": "Rainfall_Deficit_pct",
        "target": "Yield_tonnes_per_ha",
        "train_year_start": int(df["Rainfall_Year"].iloc[0]),
        "train_year_end": int(df["Rainfall_Year"].iloc[split_index - 1]),
        "test_year_start": int(df["Rainfall_Year"].iloc[split_index]),
        "test_year_end": int(df["Rainfall_Year"].iloc[-1]),
        "training_samples": len(X_train),
        "test_samples": len(X_test)
    }

    model_file = MODEL_DIR / f"{name}.joblib"
    joblib.dump(bundle, model_file)

    print("\nTraining complete.")
    print("------------------------------")
    print("Crop:", args.crop)
    print("Season:", args.season)
    print("Training observations:", len(X_train))
    print("Testing observations:", len(X_test))
    print("Intercept (beta_0):", model.intercept_)
    print("Slope (beta_1):", model.coef_[0])
    print("Sigma:", sigma)
    print("Model saved:", model_file)
    print("Test predictions:", test_file)


if __name__ == "__main__":
    main()
