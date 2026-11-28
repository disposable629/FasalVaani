
from pathlib import Path
import argparse
import re

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "trained_models"


def slugify(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)

    args = parser.parse_args()

    name = f"{slugify(args.crop)}_{slugify(args.season)}"

    model_file = MODEL_DIR / f"{name}.joblib"
    test_file = MODEL_DIR / f"{name}_test_predictions.csv"

    if not model_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "Model or test predictions missing. Train the model first."
        )

    bundle = joblib.load(model_file)
    df = pd.read_csv(test_file)

    actual = df["Yield_tonnes_per_ha"]
    predicted = df["Predicted_Yield"]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted) if len(df) >= 2 else float("nan")

    print("\nMODEL EVALUATION")
    print("==============================")
    print("Crop:", bundle["crop"])
    print("Season:", bundle["season"])
    print("Test observations:", len(df))
    print("MAE:", round(mae, 4), "tonnes/ha")
    print("RMSE:", round(rmse, 4), "tonnes/ha")
    print("R²:", round(r2, 4))

    print("\nActual vs predicted:")
    print(
        df[
            [
                "Agricultural_Year",
                "Yield_tonnes_per_ha",
                "Predicted_Yield"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
