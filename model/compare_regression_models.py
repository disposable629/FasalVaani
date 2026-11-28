
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge, HuberRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.exceptions import ConvergenceWarning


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

OUTPUT_DIR = ROOT / "model" / "regression_comparison"
PLOT_DIR = OUTPUT_DIR / "plots"

N_OUTER_SPLITS = 4
OUTER_TEST_SIZE = 3

N_INNER_SPLITS = 3
INNER_TEST_SIZE = 2

# Ridge regularisation candidates.
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

# Huber configuration.
HUBER_EPSILON = 1.35
HUBER_ALPHA = 0.0001
HUBER_MAX_ITER = 10000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

required_columns = [
    "Rainfall_Year",
    "Rainfall_Deficit_pct",
    "Yield_tonnes_per_ha",
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

for column in required_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

df = (
    df.dropna(subset=required_columns)
    .sort_values("Rainfall_Year")
    .reset_index(drop=True)
)

years = df["Rainfall_Year"].to_numpy(dtype=int)

rainfall = df["Rainfall_Deficit_pct"].to_numpy()
yield_values = df["Yield_tonnes_per_ha"].to_numpy()

# Same time feature used in our previous experiments.
time_trend = years - years[0]

X = np.column_stack([
    rainfall,
    time_trend
])

y = yield_values

feature_names = [
    "Rainfall_Deficit_pct",
    "Time_Trend"
]

if len(df) < N_OUTER_SPLITS * OUTER_TEST_SIZE + 2:
    raise ValueError(
        "Insufficient observations for outer cross-validation."
    )


# ============================================================
# MODEL BUILDERS
# ============================================================

def build_ridge(alpha):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", Ridge(alpha=alpha))
    ])


def build_huber():
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "regressor",
            HuberRegressor(
                epsilon=HUBER_EPSILON,
                alpha=HUBER_ALPHA,
                max_iter=HUBER_MAX_ITER
            )
        )
    ])


# ============================================================
# RIDGE ALPHA SELECTION
# ============================================================

def select_ridge_alpha(X_train, y_train):
    """
    Select Ridge alpha using chronological inner CV.

    Only the outer training data is used here.
    StandardScaler is fitted independently inside each
    inner training fold through the Pipeline.
    """

    inner_splitter = TimeSeriesSplit(
        n_splits=N_INNER_SPLITS,
        test_size=INNER_TEST_SIZE
    )

    alpha_results = []

    for alpha in RIDGE_ALPHAS:

        fold_errors = []

        for inner_train_idx, inner_val_idx in inner_splitter.split(
            X_train
        ):

            model = build_ridge(alpha)

            model.fit(
                X_train[inner_train_idx],
                y_train[inner_train_idx]
            )

            predictions = model.predict(
                X_train[inner_val_idx]
            )

            mae = mean_absolute_error(
                y_train[inner_val_idx],
                predictions
            )

            fold_errors.append(mae)

        alpha_results.append({
            "alpha": alpha,
            "mean_inner_mae": np.mean(fold_errors)
        })

    results = pd.DataFrame(alpha_results)

    best_index = results["mean_inner_mae"].idxmin()

    return (
        float(results.loc[best_index, "alpha"]),
        results
    )


# ============================================================
# COEFFICIENT EXTRACTION
# ============================================================

def get_original_scale_coefficients(model):
    """
    Convert coefficients from a StandardScaler pipeline
    back to the original feature scale.
    """

    scaler = model.named_steps["scaler"]
    regressor = model.named_steps["regressor"]

    coefficients = regressor.coef_ / scaler.scale_

    intercept = (
        regressor.intercept_
        - np.sum(coefficients * scaler.mean_)
    )

    return float(intercept), coefficients


# ============================================================
# CROSS-VALIDATION
# ============================================================

outer_splitter = TimeSeriesSplit(
    n_splits=N_OUTER_SPLITS,
    test_size=OUTER_TEST_SIZE
)

prediction_records = []
metric_records = []
coefficient_records = []
ridge_tuning_records = []

model_names = [
    "OLS",
    "Ridge",
    "Huber",
    "Mean_Baseline"
]

print("=" * 70)
print("REGRESSION MODEL COMPARISON")
print("=" * 70)

print(f"Observations: {len(df)}")
print(f"Year range: {years.min()} - {years.max()}")
print(f"Outer folds: {N_OUTER_SPLITS}")
print(f"Test observations per fold: {OUTER_TEST_SIZE}")

for fold, (train_idx, test_idx) in enumerate(
    outer_splitter.split(X), start=1
):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y[train_idx]
    y_test = y[test_idx]

    # --------------------------------------------------------
    # OLS
    # --------------------------------------------------------

    ols = LinearRegression()
    ols.fit(X_train, y_train)

    pred_ols = ols.predict(X_test)

    # --------------------------------------------------------
    # RIDGE
    # --------------------------------------------------------

    best_alpha, tuning_results = select_ridge_alpha(
        X_train,
        y_train
    )

    ridge = build_ridge(best_alpha)
    ridge.fit(X_train, y_train)

    pred_ridge = ridge.predict(X_test)

    for _, row in tuning_results.iterrows():
        ridge_tuning_records.append({
            "Fold": fold,
            "Alpha": row["alpha"],
            "Inner_MAE": row["mean_inner_mae"],
            "Selected": row["alpha"] == best_alpha
        })

    # --------------------------------------------------------
    # HUBER
    # --------------------------------------------------------

    huber = build_huber()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        huber.fit(X_train, y_train)

        for warning in caught:
            if issubclass(warning.category, ConvergenceWarning):
                print(
                    f"WARNING: Huber convergence warning "
                    f"in fold {fold}: {warning.message}"
                )

    pred_huber = huber.predict(X_test)

    # --------------------------------------------------------
    # MEAN BASELINE
    # --------------------------------------------------------

    pred_baseline = np.full(
        len(test_idx),
        y_train.mean()
    )

    predictions = {
        "OLS": pred_ols,
        "Ridge": pred_ridge,
        "Huber": pred_huber,
        "Mean_Baseline": pred_baseline
    }

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    for model_name, model_predictions in predictions.items():

        mae = mean_absolute_error(
            y_test,
            model_predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                model_predictions
            )
        )

        r2 = r2_score(
            y_test,
            model_predictions
        )

        metric_records.append({
            "Fold": fold,
            "Model": model_name,
            "Train_Start": years[train_idx].min(),
            "Train_End": years[train_idx].max(),
            "Test_Start": years[test_idx].min(),
            "Test_End": years[test_idx].max(),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    # --------------------------------------------------------
    # COEFFICIENTS
    # --------------------------------------------------------

    ridge_intercept, ridge_coefficients = (
        get_original_scale_coefficients(ridge)
    )

    huber_intercept, huber_coefficients = (
        get_original_scale_coefficients(huber)
    )

    coefficient_records.extend([
        {
            "Fold": fold,
            "Model": "OLS",
            "Intercept": ols.intercept_,
            "Beta_Rainfall": ols.coef_[0],
            "Beta_Time": ols.coef_[1],
            "Ridge_Alpha": np.nan
        },
        {
            "Fold": fold,
            "Model": "Ridge",
            "Intercept": ridge_intercept,
            "Beta_Rainfall": ridge_coefficients[0],
            "Beta_Time": ridge_coefficients[1],
            "Ridge_Alpha": best_alpha
        },
        {
            "Fold": fold,
            "Model": "Huber",
            "Intercept": huber_intercept,
            "Beta_Rainfall": huber_coefficients[0],
            "Beta_Time": huber_coefficients[1],
            "Ridge_Alpha": np.nan
        }
    ])

    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    for i, idx in enumerate(test_idx):

        record = {
            "Fold": fold,
            "Rainfall_Year": years[idx],
            "Actual_Yield": y_test[i]
        }

        for model_name, model_predictions in predictions.items():

            record[f"{model_name}_Predicted"] = (
                model_predictions[i]
            )

            record[f"{model_name}_Residual"] = (
                y_test[i] - model_predictions[i]
            )

        prediction_records.append(record)

    # --------------------------------------------------------
    # PRINT FOLD RESULTS
    # --------------------------------------------------------

    print(
        f"\nFOLD {fold}: "
        f"Train {years[train_idx].min()}-{years[train_idx].max()} | "
        f"Test {years[test_idx].min()}-{years[test_idx].max()}"
    )

    print(f"Selected Ridge alpha: {best_alpha}")

    for model_name in model_names:

        result = metric_records[-len(model_names) + model_names.index(
            model_name
        )]

        print(
            f"  {model_name:15s} "
            f"MAE: {result['MAE']:.4f} | "
            f"RMSE: {result['RMSE']:.4f}"
        )


# ============================================================
# SAVE CSV RESULTS
# ============================================================

predictions_df = pd.DataFrame(prediction_records)
metrics_df = pd.DataFrame(metric_records)
coefficients_df = pd.DataFrame(coefficient_records)
ridge_tuning_df = pd.DataFrame(ridge_tuning_records)

predictions_df.to_csv(
    OUTPUT_DIR / "jowar_rabi_model_predictions.csv",
    index=False
)

metrics_df.to_csv(
    OUTPUT_DIR / "jowar_rabi_model_fold_metrics.csv",
    index=False
)

coefficients_df.to_csv(
    OUTPUT_DIR / "jowar_rabi_model_coefficients.csv",
    index=False
)

ridge_tuning_df.to_csv(
    OUTPUT_DIR / "jowar_rabi_ridge_tuning.csv",
    index=False
)


# ============================================================
# POOLED OUT-OF-FOLD SUMMARY
# ============================================================

summary_records = []

print("\n" + "=" * 70)
print("POOLED OUT-OF-FOLD PERFORMANCE")
print("=" * 70)

for model_name in model_names:

    predicted = predictions_df[
        f"{model_name}_Predicted"
    ]

    actual = predictions_df["Actual_Yield"]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    summary_records.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{model_name}")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R2:   {r2:.4f}")

summary_df = pd.DataFrame(summary_records)

summary_df.to_csv(
    OUTPUT_DIR / "jowar_rabi_model_summary.csv",
    index=False
)


# ============================================================
# PLOT 1: ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(13, 7))

plt.plot(
    predictions_df["Rainfall_Year"],
    predictions_df["Actual_Yield"],
    marker="o",
    linewidth=2.5,
    label="Actual Yield"
)

for model_name in ["OLS", "Ridge", "Huber"]:

    plt.plot(
        predictions_df["Rainfall_Year"],
        predictions_df[f"{model_name}_Predicted"],
        marker="s",
        linestyle="--",
        label=model_name
    )

plt.xlabel("Rainfall Year")
plt.ylabel("Yield (tonnes per hectare)")
plt.title("Actual vs Predicted Yield — Out-of-Fold Predictions")
plt.xticks(
    predictions_df["Rainfall_Year"],
    rotation=45
)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot1_actual_vs_predicted.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 2: RESIDUALS
# ============================================================

plt.figure(figsize=(13, 7))

plt.axhline(
    0,
    linestyle="--",
    linewidth=1
)

for model_name in ["OLS", "Ridge", "Huber"]:

    plt.plot(
        predictions_df["Rainfall_Year"],
        predictions_df[f"{model_name}_Residual"],
        marker="o",
        label=model_name
    )

plt.xlabel("Rainfall Year")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Out-of-Fold Residuals")
plt.xticks(
    predictions_df["Rainfall_Year"],
    rotation=45
)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot2_residuals.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 3: MAE AND RMSE PER FOLD
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, metric in zip(axes, ["MAE", "RMSE"]):

    pivot = metrics_df.pivot(
        index="Fold",
        columns="Model",
        values=metric
    )

    pivot = pivot[model_names]

    pivot.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(f"{metric} Across Folds")
    ax.set_xlabel("Fold")
    ax.set_ylabel(
        f"{metric} (tonnes per hectare)"
    )
    ax.set_xticklabels(
        [f"Fold {i}" for i in pivot.index],
        rotation=0
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot3_fold_metrics.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 4: COEFFICIENT STABILITY
# ============================================================

fig, axes = plt.subplots(2, 1, figsize=(11, 9))

for model_name in ["OLS", "Ridge", "Huber"]:

    model_coefficients = coefficients_df[
        coefficients_df["Model"] == model_name
    ]

    axes[0].plot(
        model_coefficients["Fold"],
        model_coefficients["Beta_Rainfall"],
        marker="o",
        label=model_name
    )

    axes[1].plot(
        model_coefficients["Fold"],
        model_coefficients["Beta_Time"],
        marker="o",
        label=model_name
    )

axes[0].set_title("Rainfall Coefficient Stability")
axes[0].set_ylabel("Rainfall Coefficient")
axes[0].set_xlabel("Fold")
axes[0].grid(alpha=0.3)
axes[0].legend()

axes[1].set_title("Time Trend Coefficient Stability")
axes[1].set_ylabel("Time Coefficient")
axes[1].set_xlabel("Fold")
axes[1].grid(alpha=0.3)
axes[1].legend()

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot4_coefficient_stability.png",
    dpi=300
)
plt.close()


# ============================================================
# PLOT 5: POOLED METRIC COMPARISON
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, metric in zip(axes, ["MAE", "RMSE"]):

    ax.bar(
        summary_df["Model"],
        summary_df[metric]
    )

    ax.set_title(f"Pooled {metric}")
    ax.set_ylabel(
        f"{metric} (tonnes per hectare)"
    )
    ax.tick_params(
        axis="x",
        rotation=20
    )
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "plot5_pooled_metrics.png",
    dpi=300
)
plt.close()


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 70)
print("COMPARISON COMPLETE")
print("=" * 70)

print(f"Results: {OUTPUT_DIR}")
print(f"Plots:   {PLOT_DIR}")

print("\nGenerated CSV files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(f"  {file.name}")

print("\nGenerated plots:")

for file in sorted(PLOT_DIR.glob("*.png")):
    print(f"  {file.name}")
