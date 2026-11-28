
from pathlib import Path
import argparse
import re

import joblib
import pandas as pd
from scipy.stats import norm


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "trained_models"


def slugify(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)
    parser.add_argument("--deficit", type=float, required=True)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum acceptable yield in tonnes per hectare"
    )

    args = parser.parse_args()

    name = f"{slugify(args.crop)}_{slugify(args.season)}"
    model_file = MODEL_DIR / f"{name}.joblib"

    if not model_file.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_file}"
        )

    bundle = joblib.load(model_file)
    model = bundle["model"]
    sigma = bundle["sigma"]

    X = pd.DataFrame({
        "Rainfall_Deficit_pct": [args.deficit]
    })

    predicted_yield = float(model.predict(X)[0])

    print("\nCROP YIELD PREDICTION")
    print("==============================")
    print("Crop:", bundle["crop"])
    print("Season:", bundle["season"])
    print("Rainfall deficit:", args.deficit, "%")
    print("Predicted yield:", round(predicted_yield, 4), "tonnes/ha")
    print("Residual sigma:", round(sigma, 4))

    if args.threshold is not None:

        if sigma <= 0:
            raise ValueError("Sigma must be positive.")

        probability = norm.cdf(
            (args.threshold - predicted_yield) / sigma
        )

        print("\nFAILURE RISK")
        print("------------------------------")
        print("Yield threshold:", args.threshold, "tonnes/ha")
        print(
            "Probability of yield falling below threshold:",
            f"{probability * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
