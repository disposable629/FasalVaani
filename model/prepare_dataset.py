
from pathlib import Path
import argparse
import re

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "processedDataBase" / "solapur_crop_rainfall_dataset.csv"
OUTPUT_DIR = ROOT / "processedDataBase" / "model_datasets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def slugify(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--crop", required=True)
    parser.add_argument("--season", required=True)

    args = parser.parse_args()

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Combined dataset not found: {INPUT_FILE}\n"
            "Run the rainfall extraction and combination script first."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "Crop",
        "Season",
        "Agricultural_Year",
        "Rainfall_Year",
        "Rainfall_Deficit_pct",
        "Yield_tonnes_per_ha"
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Select one crop-season combination
    selected = df[
        df["Crop"].astype(str).str.strip().str.casefold()
        == args.crop.strip().casefold()
    ].copy()

    selected = selected[
        selected["Season"].astype(str).str.strip().str.casefold()
        == args.season.strip().casefold()
    ].copy()

    if selected.empty:
        raise ValueError(
            f"No records found for {args.crop} / {args.season}"
        )

    # Convert numerical columns
    selected["Rainfall_Deficit_pct"] = pd.to_numeric(
        selected["Rainfall_Deficit_pct"],
        errors="coerce"
    )

    selected["Yield_tonnes_per_ha"] = pd.to_numeric(
        selected["Yield_tonnes_per_ha"],
        errors="coerce"
    )

    selected["Rainfall_Year"] = pd.to_numeric(
        selected["Rainfall_Year"],
        errors="coerce"
    )

    # Remove missing and invalid observations
    selected = selected.dropna(
        subset=[
            "Rainfall_Deficit_pct",
            "Yield_tonnes_per_ha",
            "Rainfall_Year"
        ]
    )

    selected = selected[
        (selected["Yield_tonnes_per_ha"] >= 0)
    ]

    # Sort chronologically
    selected = selected.sort_values("Rainfall_Year")

    # Keep only relevant columns
    output = selected[
        [
            "Crop",
            "Season",
            "Agricultural_Year",
            "Rainfall_Year",
            "Rainfall_Deficit_pct",
            "Yield_tonnes_per_ha"
        ]
    ].reset_index(drop=True)

    filename = (
        f"{slugify(args.crop)}_{slugify(args.season)}.csv"
    )

    output_file = OUTPUT_DIR / filename

    output.to_csv(output_file, index=False)

    print("\nDataset preparation complete.")
    print("Crop:", args.crop)
    print("Season:", args.season)
    print("Records:", len(output))
    print("Year range:",
          output["Rainfall_Year"].min(),
          "-",
          output["Rainfall_Year"].max())
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
