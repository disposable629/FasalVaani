
from pathlib import Path
import argparse
import re

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "processedDataBase" / "model_datasets"
MODEL_DIR = ROOT / "trained_models"

OUTPUT_DIR = ROOT / "model" / "diagnostics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def slugify(value):
    return re.sub(
        r"[^a-z0-9]+", "_", value.lower()
    ).strip("_")


# ============================================================
# LOAD DATA
# ============================================================

def load_data(crop, season):

    name = f"{slugify(crop)}_{slugify(season)}"

    dataset_file = DATA_DIR / f"{name}.csv"
    model_file = MODEL_DIR / f"{name}.joblib"
    predictions_file = MODEL_DIR / f"{name}_test_predictions.csv"

    for file in [dataset_file, model_file, predictions_file]:
        if not file.exists():
            raise FileNotFoundError(f"Missing file: {file}")

    df = pd.read_csv(dataset_file)
    predictions = pd.read_csv(predictions_file)
    bundle = joblib.load(model_file)

    return name, df, predictions, bundle


# ============================================================
# PLOT 1: RAINFALL DEFICIT VS YIELD
# ============================================================

def plot_relationship(df, crop, season, name):

    X = df["Rainfall_Deficit_pct"]
    y = df["Yield_tonnes_per_ha"]

    # Fit a line for visualization using all observations.
    # This is descriptive, not a test-set evaluation.
    visual_model = LinearRegression()
    visual_model.fit(X.to_frame(), y)

    x_line = np.linspace(X.min(), X.max(), 200)
    y_line = visual_model.predict(x_line.reshape(-1, 1))

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        X,
        y,
        s=55,
        alpha=0.8,
        label="Observed yield"
    )

    ax.plot(
        x_line,
        y_line,
        linewidth=2,
        label="Linear trend"
    )

    ax.set_title(
        f"{crop} - {season}: Rainfall Deficit vs Yield",
        fontsize=14
    )

    ax.set_xlabel("Rainfall Deficit (%)")
    ax.set_ylabel("Yield (tonnes/ha)")

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output = OUTPUT_DIR / f"{name}_plot1_relationship.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)

    print("Saved:", output)


# ============================================================
# PLOT 2: ACTUAL VS PREDICTED YIELD
# ============================================================

def plot_predictions(predictions, crop, season, name):

    df = predictions.copy()

    df = df.sort_values("Rainfall_Year")

    years = df["Rainfall_Year"]
    actual = df["Yield_tonnes_per_ha"]
    predicted = df["Predicted_Yield"]

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        years,
        actual,
        marker="o",
        linewidth=2,
        label="Actual yield"
    )

    ax.plot(
        years,
        predicted,
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Predicted yield"
    )

    ax.set_title(
        f"{crop} - {season}: Actual vs Predicted Yield",
        fontsize=14
    )

    ax.set_xlabel("Agricultural Year (starting year)")
    ax.set_ylabel("Yield (tonnes/ha)")

    ax.set_xticks(years)
    ax.set_xticklabels(
        df["Agricultural_Year"],
        rotation=45,
        ha="right"
    )

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output = OUTPUT_DIR / f"{name}_plot2_predictions.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)

    print("Saved:", output)


# ============================================================
# PLOT 3: RESIDUAL ANALYSIS
# ============================================================

def plot_residuals(predictions, crop, season, name):

    df = predictions.copy()

    actual = df["Yield_tonnes_per_ha"].to_numpy()
    predicted = df["Predicted_Yield"].to_numpy()

    residuals = actual - predicted

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        predicted,
        residuals,
        s=65,
        alpha=0.8
    )

    ax.axhline(
        0,
        linestyle="--",
        linewidth=2
    )

    ax.set_title(
        f"{crop} - {season}: Residual Analysis",
        fontsize=14
    )

    ax.set_xlabel("Predicted Yield (tonnes/ha)")
    ax.set_ylabel("Residual (Actual - Predicted)")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    output = OUTPUT_DIR / f"{name}_plot3_residuals.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)

    print("Saved:", output)

    # Residual summary
    print("\nRESIDUAL SUMMARY")
    print("------------------------------")
    print("Mean residual:", round(np.mean(residuals), 4))
    print("Residual std:", round(np.std(residuals, ddof=1), 4))
    print("Largest positive residual:", round(np.max(residuals), 4))
    print("Largest negative residual:", round(np.min(residuals), 4))


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Generate regression diagnostic plots."
    )

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)

    args = parser.parse_args()

    name, df, predictions, bundle = load_data(
        args.crop,
        args.season
    )

    print("\nMODEL DIAGNOSTICS")
    print("==============================")
    print("Crop:", args.crop)
    print("Season:", args.season)
    print("Total observations:", len(df))
    print("Test observations:", len(predictions))
    print("Output directory:", OUTPUT_DIR)

    plot_relationship(
        df, args.crop, args.season, name
    )

    plot_predictions(
        predictions, args.crop, args.season, name
    )

    plot_residuals(
        predictions, args.crop, args.season, name
    )

    print("\nAll diagnostic plots generated successfully.")


if __name__ == "__main__":
    main()
