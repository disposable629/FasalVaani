
from pathlib import Path
import re

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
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
OUTPUT_DIR = ROOT / "model" / "cross_validation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_SPLITS = 4
TEST_SIZE = 3


def slugify(value):
    return re.sub(
        r"[^a-z0-9]+", "_", value.lower()
    ).strip("_")


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


# ============================================================
# MAIN
# ============================================================

def main():

    import argparse

    parser = argparse.ArgumentParser(
        description="Compare rainfall-only and time-trend models."
    )

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)

    args = parser.parse_args()

    name = f"{slugify(args.crop)}_{slugify(args.season)}"

    dataset_file = DATA_DIR / f"{name}.csv"

    if not dataset_file.exists():
        raise FileNotFoundError(dataset_file)

    df = pd.read_csv(dataset_file)

    required_columns = [
        "Rainfall_Year",
        "Rainfall_Deficit_pct",
        "Yield_tonnes_per_ha"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Convert relevant columns to numeric
    for column in required_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = (
        df.dropna(subset=required_columns)
        .sort_values("Rainfall_Year")
        .reset_index(drop=True)
    )

    # Ensure one observation per year
    if df["Rainfall_Year"].duplicated().any():
        raise ValueError(
            "Duplicate rainfall years found. "
            "Resolve duplicates before cross-validation."
        )

    if len(df) <= N_SPLITS * TEST_SIZE:
        raise ValueError(
            "Not enough observations for the selected folds."
        )

    years = df["Rainfall_Year"].astype(int).to_numpy()
    deficits = df["Rainfall_Deficit_pct"].to_numpy()
    yields = df["Yield_tonnes_per_ha"].to_numpy()

    # Time is measured relative to the first dataset year.
    # This is only a change of time origin, not a fitted statistic.
    time = years - years[0]

    # ========================================================
    # EXPANDING-WINDOW CROSS VALIDATION
    # ========================================================

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=TEST_SIZE
    )

    results = []
    predictions = []

    print("\nEXPANDING-WINDOW CROSS VALIDATION")
    print("======================================")

    print("Crop:", args.crop)
    print("Season:", args.season)
    print("Total observations:", len(df))
    print("Number of folds:", N_SPLITS)
    print("Test observations per fold:", TEST_SIZE)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(df), start=1
    ):

        # Training data
        X_train_a = deficits[train_idx].reshape(-1, 1)

        X_train_b = np.column_stack([
            deficits[train_idx],
            time[train_idx]
        ])

        y_train = yields[train_idx]

        # Test data
        X_test_a = deficits[test_idx].reshape(-1, 1)

        X_test_b = np.column_stack([
            deficits[test_idx],
            time[test_idx]
        ])

        y_test = yields[test_idx]

        # ----------------------------------------------------
        # MODEL A: RAINFALL ONLY
        # ----------------------------------------------------

        model_a = LinearRegression()
        model_a.fit(X_train_a, y_train)

        pred_a = model_a.predict(X_test_a)

        # ----------------------------------------------------
        # MODEL B: RAINFALL + TIME TREND
        # ----------------------------------------------------

        model_b = LinearRegression()
        model_b.fit(X_train_b, y_train)

        pred_b = model_b.predict(X_test_b)

        # ----------------------------------------------------
        # BASELINE: TRAINING MEAN
        # ----------------------------------------------------

        pred_baseline = np.full(
            len(test_idx),
            y_train.mean()
        )

        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        fold_models = {
            "Rainfall_Only": pred_a,
            "Rainfall_Time_Trend": pred_b,
            "Mean_Baseline": pred_baseline
        }

        print(f"\nFOLD {fold}")
        print("--------------------------------------")

        print(
            f"Training years: {years[train_idx[0]]}"
            f" - {years[train_idx[-1]]}"
        )

        print(
            f"Testing years: {years[test_idx[0]]}"
            f" - {years[test_idx[-1]]}"
        )

        for model_name, predicted in fold_models.items():

            metrics = calculate_metrics(
                y_test,
                predicted
            )

            results.append({
                "Fold": fold,
                "Model": model_name,
                "Train_Start": years[train_idx[0]],
                "Train_End": years[train_idx[-1]],
                "Test_Start": years[test_idx[0]],
                "Test_End": years[test_idx[-1]],
                **metrics
            })

            print(
                f"{model_name:22s}"
                f" MAE: {metrics['MAE']:.4f}"
                f" | RMSE: {metrics['RMSE']:.4f}"
            )

        # Save out-of-fold predictions
        for i, idx in enumerate(test_idx):

            predictions.append({
                "Fold": fold,
                "Rainfall_Year": years[idx],
                "Agricultural_Year": (
                    df.iloc[idx]["Agricultural_Year"]
                    if "Agricultural_Year" in df.columns
                    else years[idx]
                ),
                "Actual_Yield": y_test[i],
                "Rainfall_Only_Predicted": pred_a[i],
                "Time_Trend_Predicted": pred_b[i],
                "Baseline_Predicted": pred_baseline[i]
            })

    # ========================================================
    # AGGREGATED OUT-OF-FOLD PERFORMANCE
    # ========================================================

    pred_df = pd.DataFrame(predictions)

    actual = pred_df["Actual_Yield"]

    model_columns = {
        "Rainfall_Only": "Rainfall_Only_Predicted",
        "Rainfall_Time_Trend": "Time_Trend_Predicted",
        "Mean_Baseline": "Baseline_Predicted"
    }

    summary = []

    print("\n\nOVERALL OUT-OF-FOLD PERFORMANCE")
    print("======================================")

    for model_name, column in model_columns.items():

        predicted = pred_df[column]

        metrics = calculate_metrics(
            actual,
            predicted
        )

        summary.append({
            "Model": model_name,
            **metrics
        })

        print(f"\n{model_name}")
        print("--------------------------------------")
        print(f"MAE:  {metrics['MAE']:.4f}")
        print(f"RMSE: {metrics['RMSE']:.4f}")
        print(f"R²:   {metrics['R2']:.4f}")

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(results)
    summary_df = pd.DataFrame(summary)

    fold_file = OUTPUT_DIR / f"{name}_fold_results.csv"
    summary_file = OUTPUT_DIR / f"{name}_summary.csv"
    predictions_file = OUTPUT_DIR / f"{name}_oof_predictions.csv"

    results_df.to_csv(fold_file, index=False)
    summary_df.to_csv(summary_file, index=False)
    pred_df.to_csv(predictions_file, index=False)

    print("\n\nFILES SAVED")
    print("======================================")
    print("Fold results:", fold_file)
    print("Summary:", summary_file)
    print("Predictions:", predictions_file)


if __name__ == "__main__":
    main()
