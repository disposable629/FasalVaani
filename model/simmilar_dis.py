
from pathlib import Path
import argparse
import re

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

APY_FILE = (
    ROOT / "historicCropYieldDataBase"
    / "maharashtra_all_districts_all_crops.csv"
)

RAINFALL_FILE = (
    ROOT / "processedDataBase"
    / "district_annual_monsoon_rainfall.csv"
)

OUTPUT_DIR = ROOT / "processedDataBase" / "district_selection"

CROP = "Jowar"
SEASON = "Rabi"
REFERENCE_DISTRICT = "Solapur"

MIN_COMMON_YEARS = 10

# Similarity score weights
WEIGHTS = {
    "yield_corr": 0.35,
    "rainfall_corr": 0.35,
    "yield_error": 0.15,
    "rainfall_error": 0.15,
}


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def normalize_district(value):
    value = str(value).strip().lower()

    aliases = {
        "ahmednagar": "ahilyanagar",
        "osmanabad": "dharashiv",
    }

    return aliases.get(value, value)


def agricultural_start_year(value):
    """
    Converts:
        1997-98 -> 1997
        1997-1998 -> 1997
        1997 -> 1997
    """

    match = re.search(r"(19|20)\d{2}", str(value))

    if not match:
        return np.nan

    return int(match.group())


def safe_correlation(a, b):
    if len(a) < 3:
        return 0.0

    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0

    result = np.corrcoef(a, b)[0, 1]

    if not np.isfinite(result):
        return 0.0

    return float(result)


def normalized_rmse(reference, candidate):
    """
    NRMSE relative to Solapur's standard deviation.
    Lower value means more similar.
    """

    scale = np.std(reference)

    if scale == 0:
        return np.inf

    return float(
        np.sqrt(np.mean((reference - candidate) ** 2)) / scale
    )


def correlation_score(correlation):
    """
    Converts correlation from [-1, 1] to [0, 1].
    """

    return (correlation + 1) / 2


def error_score(error):
    """
    Converts normalized error to [0, 1].
    """

    if not np.isfinite(error):
        return 0.0

    return float(np.exp(-error))


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not APY_FILE.exists():
        raise FileNotFoundError(
            f"Missing statewide APY file:\n{APY_FILE}"
        )

    if not RAINFALL_FILE.exists():
        raise FileNotFoundError(
            f"Missing district rainfall file:\n{RAINFALL_FILE}"
        )

    apy = pd.read_csv(APY_FILE)
    rainfall = pd.read_csv(RAINFALL_FILE)

    required_apy = {
        "State",
        "District",
        "Crop",
        "Season",
        "Agricultural_Year",
        "Yield_tonnes_per_ha",
    }

    required_rainfall = {
        "District",
        "Rainfall_Year",
        "Monsoon_Rainfall_mm",
    }

    if not required_apy.issubset(apy.columns):
        raise ValueError(
            f"APY missing columns: {required_apy - set(apy.columns)}"
        )

    if not required_rainfall.issubset(rainfall.columns):
        raise ValueError(
            "Rainfall CSV missing columns: "
            f"{required_rainfall - set(rainfall.columns)}"
        )

    return apy, rainfall


# --------------------------------------------------
# PREPARE CROP DATA
# --------------------------------------------------

def prepare_crop_data(apy):

    data = apy.copy()

    data["District_Key"] = data["District"].apply(
        normalize_district
    )

    data["Year"] = data["Agricultural_Year"].apply(
        agricultural_start_year
    )

    data["Yield_tonnes_per_ha"] = pd.to_numeric(
        data["Yield_tonnes_per_ha"],
        errors="coerce",
    )

    data = data[
        (data["State"].astype(str).str.contains(
            "Maharashtra", case=False, na=False
        ))
        & (data["Crop"].astype(str).str.lower() == CROP.lower())
        & (data["Season"].astype(str).str.lower() == SEASON.lower())
    ].copy()

    data = data.dropna(
        subset=["Year", "Yield_tonnes_per_ha"]
    )

    data["Year"] = data["Year"].astype(int)

    data = data.rename(
        columns={"District": "Original_District"}
    )

    # Keep one observation per district/year.
    data = data.drop_duplicates(
        subset=["District_Key", "Year"],
        keep="last",
    )

    return data


# --------------------------------------------------
# PREPARE RAINFALL DATA
# --------------------------------------------------

def prepare_rainfall_data(rainfall):

    data = rainfall.copy()

    data["District_Key"] = data["District"].apply(
        normalize_district
    )

    data["Rainfall_Year"] = pd.to_numeric(
        data["Rainfall_Year"],
        errors="coerce",
    )

    data["Monsoon_Rainfall_mm"] = pd.to_numeric(
        data["Monsoon_Rainfall_mm"],
        errors="coerce",
    )

    data = data.dropna(
        subset=["Rainfall_Year", "Monsoon_Rainfall_mm"]
    )

    data["Rainfall_Year"] = data["Rainfall_Year"].astype(int)

    # Calculate each district's own rainfall normal.
    normals = data.groupby("District_Key")[
        "Monsoon_Rainfall_mm"
    ].mean()

    data["Rainfall_Normal_mm"] = data[
        "District_Key"
    ].map(normals)

    data["Rainfall_Deficit_pct"] = (
        (
            data["Rainfall_Normal_mm"]
            - data["Monsoon_Rainfall_mm"]
        )
        / data["Rainfall_Normal_mm"]
    ) * 100

    data = data.rename(
        columns={"Rainfall_Year": "Year"}
    )

    data = data.drop_duplicates(
        subset=["District_Key", "Year"],
        keep="last",
    )

    return data[
        [
            "District_Key",
            "Year",
            "Monsoon_Rainfall_mm",
            "Rainfall_Normal_mm",
            "Rainfall_Deficit_pct",
        ]
    ]


# --------------------------------------------------
# MERGE CROP AND RAINFALL
# --------------------------------------------------

def create_combined_dataset(apy, rainfall):

    crop_data = prepare_crop_data(apy)
    rainfall_data = prepare_rainfall_data(rainfall)

    combined = crop_data.merge(
        rainfall_data,
        on=["District_Key", "Year"],
        how="inner",
    )

    combined = combined.rename(
        columns={
            "Original_District": "District",
            "Year": "Agricultural_Year_Start",
        }
    )

    combined = combined.sort_values(
        ["District", "Agricultural_Year_Start"]
    )

    return combined


# --------------------------------------------------
# DISTRICT SIMILARITY
# --------------------------------------------------

def compare_districts(combined):

    reference_key = normalize_district(
        REFERENCE_DISTRICT
    )

    reference = combined[
        combined["District_Key"] == reference_key
    ].copy()

    if reference.empty:
        raise ValueError(
            "Solapur data not found after merging. "
            "Check district names and rainfall coverage."
        )

    results = []

    for district_key, candidate in combined.groupby(
        "District_Key"
    ):

        if district_key == reference_key:
            continue

        # Match the same agricultural years.
        matched = reference[
            [
                "Agricultural_Year_Start",
                "Yield_tonnes_per_ha",
                "Rainfall_Deficit_pct",
            ]
        ].merge(
            candidate[
                [
                    "Agricultural_Year_Start",
                    "Yield_tonnes_per_ha",
                    "Rainfall_Deficit_pct",
                ]
            ],
            on="Agricultural_Year_Start",
            suffixes=("_solapur", "_candidate"),
        )

        matched = matched.replace(
            [np.inf, -np.inf], np.nan
        ).dropna()

        n = len(matched)

        if n < MIN_COMMON_YEARS:
            continue

        solapur_yield = matched[
            "Yield_tonnes_per_ha_solapur"
        ].to_numpy()

        candidate_yield = matched[
            "Yield_tonnes_per_ha_candidate"
        ].to_numpy()

        solapur_rain = matched[
            "Rainfall_Deficit_pct_solapur"
        ].to_numpy()

        candidate_rain = matched[
            "Rainfall_Deficit_pct_candidate"
        ].to_numpy()

        yield_corr = safe_correlation(
            solapur_yield,
            candidate_yield,
        )

        rainfall_corr = safe_correlation(
            solapur_rain,
            candidate_rain,
        )

        yield_error = normalized_rmse(
            solapur_yield,
            candidate_yield,
        )

        rainfall_error = normalized_rmse(
            solapur_rain,
            candidate_rain,
        )

        # Composite similarity score.
        score = 100 * (
            WEIGHTS["yield_corr"]
            * correlation_score(yield_corr)

            + WEIGHTS["rainfall_corr"]
            * correlation_score(rainfall_corr)

            + WEIGHTS["yield_error"]
            * error_score(yield_error)

            + WEIGHTS["rainfall_error"]
            * error_score(rainfall_error)
        )

        original_name = candidate[
            "District"
        ].iloc[0]

        results.append({
            "District": original_name,
            "Common_Years": n,
            "First_Common_Year": int(
                matched["Agricultural_Year_Start"].min()
            ),
            "Last_Common_Year": int(
                matched["Agricultural_Year_Start"].max()
            ),
            "Yield_Correlation": yield_corr,
            "Rainfall_Deficit_Correlation": rainfall_corr,
            "Yield_NRMSE": yield_error,
            "Rainfall_Deficit_NRMSE": rainfall_error,
            "Similarity_Score": score,
        })

    results = pd.DataFrame(results)

    if results.empty:
        raise ValueError(
            "No districts have enough common observations."
        )

    return results.sort_values(
        "Similarity_Score",
        ascending=False,
    ).reset_index(drop=True)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top",
        type=int,
        default=4,
        help="Number of similar districts to select",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading datasets...")

    apy, rainfall = load_data()

    print("Preparing crop and rainfall data...")

    combined = create_combined_dataset(
        apy,
        rainfall,
    )

    print("Calculating district similarity...")

    ranking = compare_districts(combined)

    selected = ranking.head(args.top)["District"].tolist()

    print("\nSIMILARITY RANKING")
    print("=" * 75)

    print(
        ranking.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # Export all rankings.
    ranking.to_csv(
        OUTPUT_DIR / "district_similarity_ranking.csv",
        index=False,
    )

    # Export selected districts.
    selected_names = {
        normalize_district(name)
        for name in selected
    }

    selected_names.add(
        normalize_district(REFERENCE_DISTRICT)
    )

    merged = combined[
        combined["District_Key"].isin(selected_names)
    ].copy()

    merged = merged.sort_values(
        ["District", "Agricultural_Year_Start"]
    )

    merged.to_csv(
        OUTPUT_DIR / "selected_districts_jowar_rabi.csv",
        index=False,
    )

    print("\nSELECTED DISTRICTS")
    print("=" * 40)

    print(REFERENCE_DISTRICT)

    for index, district in enumerate(selected, start=1):
        print(f"{index}. {district}")

    print("\nOUTPUT FILES")
    print("=" * 40)

    print(
        OUTPUT_DIR / "district_similarity_ranking.csv"
    )

    print(
        OUTPUT_DIR / "selected_districts_jowar_rabi.csv"
    )

    print("\nTotal merged observations:", len(merged))
    print("Total districts:", merged["District"].nunique())


if __name__ == "__main__":
    main()
