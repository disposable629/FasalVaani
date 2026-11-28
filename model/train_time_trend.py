
from pathlib import Path
import re
import math

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "processedDataBase" / "model_datasets"
MODEL_DIR = ROOT / "trained_models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def slugify(value):
    return re.sub(
        r"[^a-z0-9]+", "_", value.lower()
    ).strip("_")


# ============================================================
# TRAIN MODEL
# ============================================================

def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Train rainfall + time trend regression model."
    )

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)

    args = parser.parse_args()

    name = f"{slugify(args.crop)}_{slugify(args.season)}"

    data_file = DATA_DIR / f"{name}.csv"

    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_file}"
        )

    df = pd.read_csv(data_file)

    required_columns = [
        "Rainfall_Year",
        "Rainfall_Deficit_pct",
        "Yield_tonnes_per_ha"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Convert values to numeric
    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(subset=required_columns)

    # Sort chronologically
    df = df.sort_values("Rainfall_Year").reset_index(drop=True)

    if len(df) < 10:
        raise ValueError("Insufficient observations for training.")

    # ========================================================
    # CHRONOLOGICAL TRAIN / TEST SPLIT
    # ========================================================

    test_size = max(2, math.ceil(len(df) * 0.20))
    split_index = len(df) - test_size

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    # Use the first training year as the time origin.
    # This makes the time coefficient interpretable per year.
    time_origin = int(train_df["Rainfall_Year"].min())

    train_df["Time_Trend"] = (
        train_df["Rainfall_Year"] - time_origin
    )

    test_df["Time_Trend"] = (
        test_df["Rainfall_Year"] - time_origin
    )

    features = [
        "Rainfall_Deficit_pct",
        "Time_Trend"
    ]

    X_train = train_df[features]
    X_test = test_df[features]

    y_train = train_df["Yield_tonnes_per_ha"]
    y_test = test_df["Yield_tonnes_per_ha"]

    # ========================================================
    # FIT LINEAR REGRESSION
    # ========================================================

    model = LinearRegression()

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    # ========================================================
    # RESIDUAL STANDARD DEVIATION (SIGMA)
    # ========================================================

    residuals = y_train.to_numpy() - train_predictions

    # Three fitted parameters:
    # beta_0, beta_1, beta_2
    degrees_of_freedom = len(residuals) - 3

    if degrees_of_freedom <= 0:
        raise ValueError(
            "Insufficient degrees of freedom to estimate sigma."
        )

    sigma = float(
        np.sqrt(
            np.sum(residuals ** 2) / degrees_of_freedom
        )
    )

    # ========================================================
    # EVALUATION
    # ========================================================

    mae = mean_absolute_error(
        y_test,
        test_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            test_predictions
        )
    )

    r2 = r2_score(
        y_test,
        test_predictions
    )

    # ========================================================
    # SAVE TEST PREDICTIONS
    # ========================================================

    test_df["Predicted_Yield"] = test_predictions

    test_df["Residual"] = (
        test_df["Yield_tonnes_per_ha"]
        - test_df["Predicted_Yield"]
    )

    prediction_file = (
        MODEL_DIR / f"{name}_time_trend_test_predictions.csv"
    )

    test_df.to_csv(prediction_file, index=False)

    # ========================================================
    # SAVE MODEL
    # ========================================================

    bundle = {
        "model": model,
        "sigma": sigma,
        "crop": args.crop,
        "season": args.season,
        "features": features,
        "target": "Yield_tonnes_per_ha",
        "time_origin": time_origin,
        "training_samples": len(train_df),
        "test_samples": len(test_df),
        "train_year_start": int(train_df["Rainfall_Year"].min()),
        "train_year_end": int(train_df["Rainfall_Year"].max()),
        "test_year_start": int(test_df["Rainfall_Year"].min()),
        "test_year_end": int(test_df["Rainfall_Year"].max())
    }

    model_file = (
        MODEL_DIR / f"{name}_time_trend.joblib"
    )

    joblib.dump(bundle, model_file)

    # ========================================================
    # RESULTS
    # ========================================================

    print("\nTIME TREND MODEL TRAINING COMPLETE")
    print("======================================")

    print("Crop:", args.crop)
    print("Season:", args.season)

    print("\nMODEL EQUATION")

    print(
        f"Y = {model.intercept_:.6f}"
        f" + ({model.coef_[0]:.6f} × Rainfall_Deficit)"
        f" + ({model.coef_[1]:.6f} × Time_Trend)"
    )

    print("\nMODEL PARAMETERS")
    print("--------------------------------------")

    print("Intercept:", model.intercept_)
    print("Rainfall coefficient:", model.coef_[0])
    print("Time coefficient:", model.coef_[1])
    print("Time origin:", time_origin)
    print("Sigma:", sigma)

    print("\nDATA SPLIT")
    print("--------------------------------------")

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    print(
        "Training years:",
        train_df["Rainfall_Year"].min(),
        "-",
        train_df["Rainfall_Year"].max()
    )

    print(
        "Testing years:",
        test_df["Rainfall_Year"].min(),
        "-",
        test_df["Rainfall_Year"].max()
    )

    print("\nTEST PERFORMANCE")
    print("--------------------------------------")

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R²:", round(r2, 4))

    print("\nACTUAL VS PREDICTED")
    print("--------------------------------------")

    print(
        test_df[
            [
                "Agricultural_Year",
                "Yield_tonnes_per_ha",
                "Predicted_Yield",
                "Residual"
            ]
        ].to_string(index=False)
    )

    print("\nFILES SAVED")
    print("--------------------------------------")
    print("Model:", model_file)
    print("Predictions:", prediction_file)


if __name__ == "__main__":
    main()
