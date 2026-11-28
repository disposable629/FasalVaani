
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    ROOT
    / "processedDataBase"
    / "model_datasets"
    / "jowar_rabi.csv"
)

OUTPUT_DIR = ROOT / "model" / "cross_validation"
PLOT_DIR = OUTPUT_DIR / "plots"

N_SPLITS = 4
TEST_SIZE = 3

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD AND PREPARE DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

required_columns = [
    "Rainfall_Year",
    "Rainfall_Deficit_pct",
    "Yield_tonnes_per_ha",
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["Rainfall_Year"] = pd.to_numeric(
    df["Rainfall_Year"], errors="coerce"
)

df["Rainfall_Deficit_pct"] = pd.to_numeric(
    df["Rainfall_Deficit_pct"], errors="coerce"
)

df["Yield_tonnes_per_ha"] = pd.to_numeric(
    df["Yield_tonnes_per_ha"], errors="coerce"
)

df = (
    df.dropna(subset=required_columns)
    .sort_values("Rainfall_Year")
    .reset_index(drop=True)
)

if len(df) < N_SPLITS * TEST_SIZE + 2:
    raise ValueError(
        "Not enough observations for the requested "
        "expanding-window cross-validation."
    )

years = df["Rainfall_Year"].to_numpy(dtype=int)

rainfall = df["Rainfall_Deficit_pct"].to_numpy().reshape(-1, 1)

yield_values = df["Yield_tonnes_per_ha"].to_numpy()

# Keep the same time origin for every fold.
time_trend = (years - years[0]).reshape(-1, 1)

print("=" * 65)
print("CROSS-VALIDATION ANALYSIS")
print("=" * 65)
print(f"Observations: {len(df)}")
print(f"Year range: {years.min()} - {years.max()}")
print(f"Number of folds: {N_SPLITS}")
print(f"Test observations per fold: {TEST_SIZE}")


# ============================================================
# EXPANDING-WINDOW CROSS VALIDATION
# ============================================================

splitter = TimeSeriesSplit(
    n_splits=N_SPLITS,
    test_size=TEST_SIZE
)

prediction_records = []
metric_records = []
coefficient_records = []

for fold, (train_idx, test_idx) in enumerate(
    splitter.split(df), start=1
):

    X_train_rain = rainfall[train_idx]
    X_test_rain = rainfall[test_idx]

    X_train_trend = np.column_stack([
        rainfall[train_idx].ravel(),
        time_trend[train_idx].ravel()
    ])

    X_test_trend = np.column_stack([
        rainfall[test_idx].ravel(),
        time_trend[test_idx].ravel()
    ])

    y_train = yield_values[train_idx]
    y_test = yield_values[test_idx]

    # --------------------------------------------------------
    # MODEL A: RAINFALL ONLY
    # --------------------------------------------------------

    model_a = LinearRegression()
    model_a.fit(X_train_rain, y_train)

    pred_a = model_a.predict(X_test_rain)

    # --------------------------------------------------------
    # MODEL B: RAINFALL + TIME TREND
    # --------------------------------------------------------

    model_b = LinearRegression()
    model_b.fit(X_train_trend, y_train)

    pred_b = model_b.predict(X_test_trend)

    # --------------------------------------------------------
    # BASELINE: TRAINING MEAN
    # --------------------------------------------------------

    pred_baseline = np.full(
        shape=len(test_idx),
        fill_value=y_train.mean()
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    models = {
        "Rainfall_Only": pred_a,
        "Rainfall_Time_Trend": pred_b,
        "Mean_Baseline": pred_baseline,
    }

    for model_name, predictions in models.items():

        mae = mean_absolute_error(y_test, predictions)

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(y_test, predictions)

        metric_records.append({
            "Fold": fold,
            "Model": model_name,
            "Train_Start": years[train_idx].min(),
            "Train_End": years[train_idx].max(),
            "Test_Start": years[test_idx].min(),
            "Test_End": years[test_idx].max(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

    # --------------------------------------------------------
    # SAVE COEFFICIENTS
    # --------------------------------------------------------

    coefficient_records.append({
        "Fold": fold,
        "Train_Start": years[train_idx].min(),
        "Train_End": years[train_idx].max(),

        "Rainfall_Only_Intercept": model_a.intercept_,
        "Rainfall_Only_Beta_Rainfall": model_a.coef_[0],

        "Trend_Intercept": model_b.intercept_,
        "Trend_Beta_Rainfall": model_b.coef_[0],
        "Trend_Beta_Time": model_b.coef_[1],
    })

    # --------------------------------------------------------
    # SAVE OUT-OF-FOLD PREDICTIONS
    # --------------------------------------------------------

    for i, idx in enumerate(test_idx):

        prediction_records.append({
            "Fold": fold,
            "Rainfall_Year": years[idx],
            "Actual_Yield": y_test[i],

            "Rainfall_Only_Predicted": pred_a[i],
            "Rainfall_Only_Residual": y_test[i] - pred_a[i],

            "Rainfall_Time_Trend_Predicted": pred_b[i],
            "Rainfall_Time_Trend_Residual": y_test[i] - pred_b[i],

            "Baseline_Predicted": pred_baseline[i],
            "Baseline_Residual": y_test[i] - pred_baseline[i],
        })

    print(
        f"\nFold {fold}: "
        f"Train {years[train_idx].min()}-{years[train_idx].max()} | "
        f"Test {years[test_idx].min()}-{years[test_idx].max()}"
    )

    print(
        f"  Rainfall only: MAE={mean_absolute_error(y_test, pred_a):.4f} "
        f"RMSE={np.sqrt(mean_squared_error(y_test, pred_a)):.4f}"
    )

    print(
        f"  Rainfall + trend: MAE={mean_absolute_error(y_test, pred_b):.4f} "
        f"RMSE={np.sqrt(mean_squared_error(y_test, pred_b)):.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

predictions_df = pd.DataFrame(prediction_records)
metrics_df = pd.DataFrame(metric_records)
coefficients_df = pd.DataFrame(coefficient_records)

predictions_file = OUTPUT_DIR / "jowar_rabi_oof_predictions.csv"
metrics_file = OUTPUT_DIR / "jowar_rabi_fold_metrics.csv"
coefficients_file = OUTPUT_DIR / "jowar_rabi_fold_coefficients.csv"

predictions_df.to_csv(predictions_file, index=False)
metrics_df.to_csv(metrics_file, index=False)
coefficients_df.to_csv(coefficients_file, index=False)

print("\nSaved:")
print(predictions_file)
print(metrics_file)
print(coefficients_file)


# ============================================================
# PLOT 1: ACTUAL VS PREDICTED YIELD
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    predictions_df["Rainfall_Year"],
    predictions_df["Actual_Yield"],
    marker="o",
    linewidth=2,
    label="Actual Yield"
)

plt.plot(
    predictions_df["Rainfall_Year"],
    predictions_df["Rainfall_Only_Predicted"],
    marker="s",
    linestyle="--",
    label="Rainfall Only"
)

plt.plot(
    predictions_df["Rainfall_Year"],
    predictions_df["Rainfall_Time_Trend_Predicted"],
    marker="^",
    linestyle="--",
    label="Rainfall + Time Trend"
)

plt.xlabel("Rainfall Year")
plt.ylabel("Yield (tonnes per hectare)")
plt.title("Out-of-Fold Actual vs Predicted Yield")
plt.xticks(predictions_df["Rainfall_Year"], rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot1_actual_vs_predicted.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 2: RESIDUALS VS YEAR
# ============================================================

plt.figure(figsize=(12, 6))

plt.axhline(0, linestyle="--", linewidth=1)

plt.scatter(
    predictions_df["Rainfall_Year"],
    predictions_df["Rainfall_Only_Residual"],
    marker="o",
    label="Rainfall Only"
)

plt.scatter(
    predictions_df["Rainfall_Year"],
    predictions_df["Rainfall_Time_Trend_Residual"],
    marker="s",
    label="Rainfall + Time Trend"
)

plt.xlabel("Rainfall Year")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Out-of-Fold Residuals vs Year")
plt.xticks(predictions_df["Rainfall_Year"], rotation=45)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot2_residuals_vs_year.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 3: COEFFICIENT STABILITY
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(10, 9))

folds = coefficients_df["Fold"]

axes[0].plot(
    folds,
    coefficients_df["Rainfall_Only_Beta_Rainfall"],
    marker="o",
    label="Rainfall Only"
)

axes[0].plot(
    folds,
    coefficients_df["Trend_Beta_Rainfall"],
    marker="s",
    label="Rainfall + Time Trend"
)

axes[0].set_title("Rainfall Coefficient Across Folds")
axes[0].set_xlabel("Fold")
axes[0].set_ylabel("Rainfall Coefficient")
axes[0].set_xticks(folds)
axes[0].grid(alpha=0.3)
axes[0].legend()

axes[1].plot(
    folds,
    coefficients_df["Trend_Beta_Time"],
    marker="o",
    label="Time Trend Coefficient"
)

axes[1].set_title("Time Trend Coefficient Across Folds")
axes[1].set_xlabel("Fold")
axes[1].set_ylabel("Time Coefficient")
axes[1].set_xticks(folds)
axes[1].grid(alpha=0.3)
axes[1].legend()

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot3_coefficient_stability.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 4: MAE AND RMSE COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

model_order = [
    "Rainfall_Only",
    "Rainfall_Time_Trend",
    "Mean_Baseline",
]

model_labels = [
    "Rainfall Only",
    "Rainfall + Trend",
    "Mean Baseline",
]

for ax, metric in zip(axes, ["MAE", "RMSE"]):

    pivot = metrics_df.pivot(
        index="Fold",
        columns="Model",
        values=metric
    )

    pivot = pivot[model_order]

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"{metric} Across Folds")
    ax.set_xlabel("Fold")
    ax.set_ylabel(f"{metric} (tonnes per hectare)")
    ax.set_xticklabels(
        [f"Fold {i}" for i in pivot.index],
        rotation=0
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(model_labels)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot4_fold_metrics.png",
    dpi=300
)
plt.close()


# ============================================================
# POOLED OUT-OF-FOLD SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("POOLED OUT-OF-FOLD PERFORMANCE")
print("=" * 65)

for model_name, column in [
    ("Rainfall Only", "Rainfall_Only_Predicted"),
    ("Rainfall + Time Trend", "Rainfall_Time_Trend_Predicted"),
    ("Mean Baseline", "Baseline_Predicted"),
]:

    actual = predictions_df["Actual_Yield"]
    predicted = predictions_df[column]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print(f"\n{model_name}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")


# ============================================================
# FINISH
# ============================================================

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("=" * 65)

print(f"Plots saved in: {PLOT_DIR}")
print("\nGenerated plots:")

for file in sorted(PLOT_DIR.glob("*.png")):
    print(f"  {file.name}")
