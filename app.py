
from __future__ import annotations

import calendar
import re
from datetime import date
from pathlib import Path

import geopandas as gpd
import imdlib as imd
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shapely
import streamlit as st
from scipy.stats import norm
import plotly.graph_objects as go

import train_v4 as training


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "research_pipeline_output_v3"

MODEL_FILE = OUTPUT_DIR / "trained_models_skillful.joblib"
NORMALS_FILE = OUTPUT_DIR / "district_monthly_rainfall_normals.csv"
HISTORY_FILE = OUTPUT_DIR / "crop_yield_monthly_rainfall_dataset.csv"
CV_FILE = OUTPUT_DIR / "expanding_cv_predictions.csv"
BOUNDARY_FILE = BASE_DIR / "boundaries" / "maharashtra_wgs84.geojson"

TARGETS = [
    {"crop": "Urad", "district": "Sangli"},
    {"crop": "Maize", "district": "Beed"},
    {"crop": "Urad", "district": "Dharashiv"},
    {"crop": "Tur", "district": "Beed"},
    {"crop": "Gram", "district": "Ahilyanagar"},
]

REQUIRED_DISTRICTS = {
    "ahmednagar",
    "beed",
    "osmanabad",
    "sangli",
}

st.set_page_config(
    page_title="Fasal Vaani",
    page_icon="🌾",
    layout="wide",
)


# ============================================================
# LANGUAGE SELECTION AND TRANSLATIONS
# ============================================================

LANGUAGES = {
    "🇬🇧 English": "en",
    "🇮🇳 मराठी": "mr",
    "🇮🇳 हिन्दी": "hi",
}

TRANSLATIONS = {
    "en": {
        "title": "🌾 Fasal Vaani",
        "year": "crop outlook · Maharashtra",
        "outlook": "Crop risk outlook",
        "predicted": "Predicted yield",
        "failure": "estimated failure probability",
        "low": "Low risk",
        "mid": "Mid risk",
        "high": "High risk",
        "unavailable": "Unavailable",
        "no_risk": (
            "Risk predictions are not available yet. "
            "Open the technical page for the data and status details."
        ),
        "risk_explanation": (
            "Risk means the model-estimated chance that yield falls below "
            "70% of the latest five available years' average. "
            "This is a research estimate, not an official crop-loss declaration."
        ),
        "technical_link": (
            "Want the data, charts, model details and methodology? "
            "Open **For nerds** from the sidebar."
        ),
        "crop": {
            "Urad": "Urad",
            "Maize": "Maize",
            "Tur": "Tur",
            "Gram": "Gram",
        },
        "district": {
            "Sangli": "Sangli",
            "Beed": "Beed",
            "Dharashiv": "Dharashiv",
            "Ahilyanagar": "Ahilyanagar",
        },
    },

    "mr": {
        "title": "🌾 फसल वाणी",
        "year": "पीक अंदाज · महाराष्ट्र",
        "outlook": "पीक जोखीम अंदाज",
        "predicted": "अंदाजित पीक उत्पादन",
        "failure": "उत्पादन घटण्याची अंदाजित शक्यता",
        "low": "कमी जोखीम",
        "mid": "मध्यम जोखीम",
        "high": "उच्च जोखीम",
        "unavailable": "उपलब्ध नाही",
        "no_risk": (
            "सध्या जोखीम अंदाज उपलब्ध नाहीत. "
            "डेटा आणि अधिक माहितीसाठी For nerds पेज उघडा."
        ),
        "risk_explanation": (
            "जोखीम म्हणजे मागील उपलब्ध पाच वर्षांच्या सरासरी उत्पादनाच्या "
            "७०% पेक्षा उत्पादन कमी होण्याची मॉडेलने मोजलेली शक्यता. "
            "हा संशोधनावर आधारित अंदाज आहे, अधिकृत पीक नुकसान घोषणा नाही."
        ),
        "technical_link": (
            "डेटा, आलेख, मॉडेलची माहिती आणि कार्यपद्धती पाहण्यासाठी "
            "साइडबारमधील **For nerds** पेज उघडा."
        ),
        "crop": {
            "Urad": "उडीद",
            "Maize": "मका",
            "Tur": "तूर",
            "Gram": "हरभरा",
        },
        "district": {
            "Sangli": "सांगली",
            "Beed": "बीड",
            "Dharashiv": "धाराशिव",
            "Ahilyanagar": "अहिल्यानगर",
        },
    },

    "hi": {
        "title": "🌾 फसल वाणी",
        "year": "फसल पूर्वानुमान · महाराष्ट्र",
        "outlook": "फसल जोखिम पूर्वानुमान",
        "predicted": "अनुमानित फसल उत्पादन",
        "failure": "उत्पादन में गिरावट की अनुमानित संभावना",
        "low": "कम जोखिम",
        "mid": "मध्यम जोखिम",
        "high": "उच्च जोखिम",
        "unavailable": "उपलब्ध नहीं",
        "no_risk": (
            "अभी जोखिम पूर्वानुमान उपलब्ध नहीं हैं। "
            "डेटा और अधिक जानकारी के लिए For nerds पेज खोलें।"
        ),
        "risk_explanation": (
            "जोखिम का अर्थ है पिछले पांच उपलब्ध वर्षों के औसत उत्पादन के "
            "७०% से कम उत्पादन होने की मॉडल द्वारा अनुमानित संभावना। "
            "यह एक शोध आधारित अनुमान है, आधिकारिक फसल नुकसान की घोषणा नहीं।"
        ),
        "technical_link": (
            "डेटा, चार्ट, मॉडल की जानकारी और कार्यप्रणाली देखने के लिए "
            "साइडबार में **For nerds** पेज खोलें।"
        ),
        "crop": {
            "Urad": "उड़द",
            "Maize": "मक्का",
            "Tur": "अरहर",
            "Gram": "चना",
        },
        "district": {
            "Sangli": "सांगली",
            "Beed": "बीड",
            "Dharashiv": "धाराशिव",
            "Ahilyanagar": "अहिल्यानगर",
        },
    },
}


def tr(key):
    language = st.session_state.get("language", "en")
    return TRANSLATIONS[language].get(key, key)


@st.dialog("🌐 Choose your language / भाषा चुनें")
def language_dialog():

    st.write("Select your preferred language.")
    st.write("आपली भाषा निवडा / अपनी भाषा चुनें")

    selected = st.selectbox(
        "Language / भाषा",
        list(LANGUAGES.keys()),
        index=0,
        key="initial_language_selector",
    )

    if st.button(
        "Continue / पुढे जा / आगे बढ़ें",
        use_container_width=True,
        type="primary",
    ):
        st.session_state.language = LANGUAGES[selected]
        st.rerun()


# Ask for language on the first visit of this session.
if "language" not in st.session_state:
    language_dialog()
    st.stop()


# ============================================================
# DISTRICT NAME NORMALIZATION
# ============================================================

def canonical_district_key(name: str) -> str:

    cleaned = training.norm_name(name)

    cleaned = re.sub(
        r"\s+district$",
        "",
        cleaned,
    )

    return training.canon_key(cleaned)


# ============================================================
# LOAD MODELS
# ============================================================

@st.cache_resource
def load_models(path: str):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found:\n{path}"
        )

    models = joblib.load(path)

    if not isinstance(models, dict):
        raise ValueError(
            "Expected a dictionary in trained_models_skillful.joblib"
        )

    return models


# ============================================================
# LOAD HISTORICAL RAINFALL NORMALS
# ============================================================

@st.cache_data
def load_normals(path: str):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Rainfall normals file not found:\n{path}"
        )

    df = pd.read_csv(path)

    required = {
        "District_key",
        "Month",
        "Normal_mm",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Normals file is missing columns: {sorted(missing)}"
        )

    df["District_key"] = (
        df["District_key"]
        .astype(str)
        .map(canonical_district_key)
    )

    df["Month"] = pd.to_numeric(
        df["Month"],
        errors="coerce",
    )

    df["Normal_mm"] = pd.to_numeric(
        df["Normal_mm"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "District_key",
            "Month",
            "Normal_mm",
        ]
    )

    df["Month"] = df["Month"].astype(int)

    return df


# ============================================================
# LOAD DISTRICT POLYGONS
# ============================================================

def load_district_polygons(boundary_path: Path):

    if not boundary_path.exists():
        raise FileNotFoundError(
            f"Boundary file not found:\n{boundary_path}"
        )

    districts = training.load_districts(boundary_path)

    if districts.empty:
        raise ValueError(
            "No district polygons were loaded."
        )

    if "District" not in districts.columns:
        raise ValueError(
            "The loaded GeoDataFrame has no District column."
        )

    districts = districts.copy()

    districts["_district_norm"] = (
        districts["District"]
        .astype(str)
        .map(canonical_district_key)
    )

    districts = districts[
        districts["_district_norm"].astype(bool)
    ].copy()

    districts = districts.dissolve(
        by="_district_norm",
        as_index=False,
    )

    districts["District"] = districts["_district_norm"]

    return districts


# ============================================================
# BUILD DISTRICT GRID MASKS
# ============================================================

def build_district_masks(districts):

    lons = (
        training.LON0
        + np.arange(training.NX) * training.STEP
    )

    lats = (
        training.LAT0
        + np.arange(training.NY) * training.STEP
    )

    xx, yy = np.meshgrid(lons, lats)

    flat_lons = xx.ravel()
    flat_lats = yy.ravel()

    points = shapely.points(
        flat_lons,
        flat_lats,
    )

    masks = {}
    fallback_districts = []

    for _, row in districts.iterrows():

        district_key = row["_district_norm"]
        geometry = row.geometry

        if geometry is None or geometry.is_empty:
            continue

        minx, miny, maxx, maxy = geometry.bounds

        candidates = np.where(
            (flat_lons >= minx)
            & (flat_lons <= maxx)
            & (flat_lats >= miny)
            & (flat_lats <= maxy)
        )[0]

        indices = np.array([], dtype=int)

        if len(candidates):

            inside = shapely.covers(
                geometry,
                points[candidates],
            )

            indices = candidates[
                np.asarray(inside, dtype=bool)
            ]

        if len(indices) == 0:

            representative = geometry.representative_point()

            col = int(
                round(
                    (representative.x - training.LON0)
                    / training.STEP
                )
            )

            row_index = int(
                round(
                    (representative.y - training.LAT0)
                    / training.STEP
                )
            )

            col = min(
                max(col, 0),
                training.NX - 1,
            )

            row_index = min(
                max(row_index, 0),
                training.NY - 1,
            )

            indices = np.array(
                [
                    row_index * training.NX + col
                ],
                dtype=int,
            )

            fallback_districts.append(district_key)

        masks[district_key] = {
            "name": district_key,
            "indices": indices,
        }

    return masks, fallback_districts


# ============================================================
# LOAD AND VALIDATE MASKS
# ============================================================

def load_masks():

    districts = load_district_polygons(
        BOUNDARY_FILE
    )

    masks, fallback = build_district_masks(
        districts
    )

    missing = REQUIRED_DISTRICTS - set(masks.keys())

    if missing:

        raise ValueError(
            f"Missing district masks: {sorted(missing)}. "
            "Check the GeoJSON district labels and district column."
        )

    return masks


# ============================================================
# FIND MODEL
# ============================================================

def find_model(models, crop, district):

    wanted_crop = training.norm_name(crop)

    wanted_district = canonical_district_key(
        district
    )

    matches = []

    for payload in models.values():

        model_crop = training.norm_name(
            payload.get("crop", "")
        )

        model_district = canonical_district_key(
            payload.get("district", "")
        )

        if (
            model_crop == wanted_crop
            and model_district == wanted_district
        ):
            matches.append(payload)

    if not matches:
        return None

    for payload in matches:

        if training.norm_name(
            payload.get("season", "")
        ) == "all":
            return payload

    return matches[0]


# ============================================================
# DOWNLOAD CURRENT-YEAR IMD RAINFALL
# ============================================================

def download_current_rainfall(start_date, end_date):

    data = imd.load(
        "rain",
        start_date,
        end_date,
        source="realtime",
        progress=False,
    )

    if data is None:
        raise RuntimeError(
            "IMD returned no rainfall data."
        )

    return data


# ============================================================
# CONVERT IMD OBJECT TO NUMPY ARRAYS
# ============================================================

def get_rainfall_array(data):

    if hasattr(data, "get_xarray"):

        ds = data.get_xarray()

    elif hasattr(data, "coords"):

        ds = data

    else:

        raise TypeError(
            "Could not convert IMD data to xarray. "
            f"Received object type: {type(data)}"
        )

    if not hasattr(ds, "data_vars"):
        raise TypeError(
            "get_xarray() did not return an xarray Dataset."
        )

    if "rain" in ds.data_vars:

        da = ds["rain"]

    else:

        variables = list(ds.data_vars)

        if not variables:
            raise ValueError(
                "IMD dataset contains no data variables."
            )

        da = ds[variables[0]]

    coordinate_lookup = {
        str(name).lower(): name
        for name in list(ds.coords)
    }

    time_name = next(
        (
            coordinate_lookup[name]
            for name in ("time", "date")
            if name in coordinate_lookup
        ),
        None,
    )

    lat_name = next(
        (
            coordinate_lookup[name]
            for name in ("lat", "latitude")
            if name in coordinate_lookup
        ),
        None,
    )

    lon_name = next(
        (
            coordinate_lookup[name]
            for name in ("lon", "longitude")
            if name in coordinate_lookup
        ),
        None,
    )

    if not all(
        [time_name, lat_name, lon_name]
    ):

        raise ValueError(
            "Could not identify IMD coordinates.\n"
            f"Available coordinates: {list(ds.coords)}"
        )

    time_dim = da[time_name].dims[0]
    lat_dim = da[lat_name].dims[0]
    lon_dim = da[lon_name].dims[0]

    da = da.transpose(
        time_dim,
        lat_dim,
        lon_dim,
    )

    values = np.asarray(
        da.values,
        dtype=np.float32,
    )

    values[
        values < training.NODATA_LIMIT
    ] = np.nan

    times = pd.to_datetime(
        da[time_name].values
    )

    latitudes = np.asarray(
        da[lat_name].values,
        dtype=float,
    )

    longitudes = np.asarray(
        da[lon_name].values,
        dtype=float,
    )

    if values.ndim != 3:
        raise ValueError(
            f"Expected 3D rainfall array, got {values.shape}"
        )

    if values.shape != (
        len(times),
        len(latitudes),
        len(longitudes),
    ):

        raise ValueError(
            "Rainfall array dimensions do not match coordinates. "
            f"Array shape: {values.shape}"
        )

    return (
        values,
        times,
        latitudes,
        longitudes,
    )


# ============================================================
# MAP TRAINING GRID TO DOWNLOADED IMD GRID
# ============================================================

def map_training_grid_to_imd(
    latitudes,
    longitudes,
):

    training_lons = (
        training.LON0
        + np.arange(training.NX) * training.STEP
    )

    training_lats = (
        training.LAT0
        + np.arange(training.NY) * training.STEP
    )

    lat_indices = np.abs(
        training_lats[:, None]
        - latitudes[None, :]
    ).argmin(axis=1)

    lon_indices = np.abs(
        training_lons[:, None]
        - longitudes[None, :]
    ).argmin(axis=1)

    lat_errors = np.abs(
        training_lats
        - latitudes[lat_indices]
    )

    lon_errors = np.abs(
        training_lons
        - longitudes[lon_indices]
    )

    max_lat_error = float(
        np.max(lat_errors)
    )

    max_lon_error = float(
        np.max(lon_errors)
    )

    if (
        max_lat_error > 0.13
        or max_lon_error > 0.13
    ):

        raise ValueError(
            "IMD grid does not align with the training grid.\n"
            f"Maximum latitude difference: {max_lat_error:.4f}°\n"
            f"Maximum longitude difference: {max_lon_error:.4f}°"
        )

    return (
        lat_indices,
        lon_indices,
    )


# ============================================================
# DISTRICT MONTHLY RAINFALL
# ============================================================

def extract_district_month_totals(
    data,
    district_key,
    masks,
    requested_months,
):

    if district_key not in masks:

        raise ValueError(
            f"No district mask found for {district_key}.\n"
            f"Available masks: {sorted(masks.keys())}"
        )

    (
        values,
        times,
        latitudes,
        longitudes,
    ) = get_rainfall_array(data)

    lat_indices, lon_indices = (
        map_training_grid_to_imd(
            latitudes,
            longitudes,
        )
    )

    district_indices = masks[
        district_key
    ]["indices"]

    training_rows = (
        district_indices // training.NX
    )

    training_cols = (
        district_indices % training.NX
    )

    imd_rows = lat_indices[
        training_rows
    ]

    imd_cols = lon_indices[
        training_cols
    ]

    district_values = values[
        :,
        imd_rows,
        imd_cols,
    ]

    dates = pd.DatetimeIndex(times)

    records = []

    for month in sorted(
        set(requested_months)
    ):

        month_mask = (
            dates.month == month
        )

        if not month_mask.any():
            continue

        month_values = district_values[
            month_mask
        ]

        cell_totals = np.nansum(
            month_values,
            axis=0,
        )

        all_missing = np.isnan(
            month_values
        ).all(axis=0)

        cell_totals[
            all_missing
        ] = np.nan

        valid_cells = cell_totals[
            np.isfinite(cell_totals)
        ]

        if len(valid_cells) == 0:

            rainfall_mm = np.nan

        else:

            rainfall_mm = float(
                np.mean(valid_cells)
            )

        records.append({
            "Month": month,
            "Rainfall_mm": rainfall_mm,
            "Valid_grid_cells": int(
                len(valid_cells)
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# LAST COMPLETED MONTH
# ============================================================

def last_completed_month(today):

    final_day = calendar.monthrange(
        today.year,
        today.month,
    )[1]

    if today.day == final_day:
        return today.month

    return today.month - 1


# ============================================================
# YIELD PREDICTION
# ============================================================

def predict_one(
    payload,
    district,
    normals,
    rainfall,
    prediction_year,
):

    features = payload.get(
        "features",
        [],
    )

    if not features:
        raise ValueError(
            "Model contains no rainfall features."
        )

    district_key_value = (
        canonical_district_key(district)
    )

    feature_months = []

    for feature in features:

        match = re.fullmatch(
            r"M(\d{2})_departure",
            feature,
        )

        if not match:
            raise ValueError(
                f"Unexpected model feature: {feature}"
            )

        feature_months.append(
            int(match.group(1))
        )

    normal_rows = normals[
        normals["District_key"]
        == district_key_value
    ].copy()

    rainfall_rows = rainfall[
        rainfall["Month"].isin(
            feature_months
        )
    ].copy()

    normal_rows = normal_rows[
        normal_rows["Month"].isin(
            feature_months
        )
    ]

    merged = rainfall_rows.merge(
        normal_rows[
            ["Month", "Normal_mm"]
        ],
        on="Month",
        how="left",
    )

    merged["Departure_pct"] = np.where(
        merged["Normal_mm"] > 0,
        (
            (
                merged["Rainfall_mm"]
                - merged["Normal_mm"]
            )
            / merged["Normal_mm"]
        ) * 100.0,
        np.nan,
    )

    merged = merged.set_index(
        "Month"
    )

    missing_months = []

    for month in feature_months:

        if month not in merged.index:

            missing_months.append(month)
            continue

        departure = merged.loc[
            month,
            "Departure_pct",
        ]

        if not np.isfinite(departure):
            missing_months.append(month)

    if missing_months:

        raise ValueError(
            "Rainfall or historical normal unavailable for months: "
            + ", ".join(
                calendar.month_name[m]
                for m in missing_months
            )
        )

    feature_values = []

    for feature in features:

        month = int(
            feature[1:3]
        )

        feature_values.append(
            float(
                merged.loc[
                    month,
                    "Departure_pct",
                ]
            )
        )

    X = np.asarray(
        [feature_values],
        dtype=float,
    )

    model = payload["model"]

    slope, intercept, x0 = (
        payload["trend"]
    )

    trend_prediction = (
        intercept
        + slope * (
            prediction_year - x0
        )
    )

    rainfall_adjustment = float(
        model.predict(X)[0]
    )

    predicted_yield = (
        trend_prediction
        + rainfall_adjustment
    )

    return {
        "prediction": float(
            predicted_yield
        ),
        "trend_prediction": float(
            trend_prediction
        ),
        "rainfall_adjustment": float(
            rainfall_adjustment
        ),
        "features": features,
        "feature_values": feature_values,
        "feature_months": feature_months,
        "rainfall_details": merged.reset_index(),
    }


# ============================================================
# HISTORICAL YIELD AND OUT-OF-SAMPLE ERROR DATA
# ============================================================

@st.cache_data
def load_risk_data(history_path: str, cv_path: str):

    history_path = Path(history_path)
    cv_path = Path(cv_path)

    if not history_path.exists():
        raise FileNotFoundError(
            f"Historical yield file not found: {history_path}"
        )

    if not cv_path.exists():
        raise FileNotFoundError(
            f"Cross-validation file not found: {cv_path}"
        )

    history = pd.read_csv(history_path)
    cv = pd.read_csv(cv_path)

    required_history = {
        "Crop", "District", "Year", "Yield"
    }

    missing_history = (
        required_history - set(history.columns)
    )

    if missing_history:
        raise ValueError(
            f"Historical yield file is missing columns: {sorted(missing_history)}"
        )

    required_cv = {
        "Crop", "District", "Actual"
    }

    missing_cv = required_cv - set(cv.columns)

    if missing_cv:
        raise ValueError(
            f"Cross-validation file is missing columns: {sorted(missing_cv)}"
        )

    history = history.copy()
    cv = cv.copy()

    history["Crop_key"] = history["Crop"].map(
        lambda value: training.norm_name(str(value))
    )

    cv["Crop_key"] = cv["Crop"].map(
        lambda value: training.norm_name(str(value))
    )

    if "District_key" in history.columns:

        history["District_key_norm"] = history["District_key"].map(
            lambda value: canonical_district_key(str(value))
            if pd.notna(value) else ""
        )

    else:

        history["District_key_norm"] = history["District"].map(
            lambda value: canonical_district_key(str(value))
            if pd.notna(value) else ""
        )

    cv["District_key_norm"] = cv["District"].map(
        lambda value: canonical_district_key(str(value))
        if pd.notna(value) else ""
    )

    history["Year"] = pd.to_numeric(
        history["Year"],
        errors="coerce",
    )

    history["Yield"] = pd.to_numeric(
        history["Yield"],
        errors="coerce",
    )

    cv["Actual"] = pd.to_numeric(
        cv["Actual"],
        errors="coerce",
    )

    for column in ("Pred_OLS", "Pred_RF"):

        if column in cv.columns:

            cv[column] = pd.to_numeric(
                cv[column],
                errors="coerce",
            )

    return history, cv


def selected_prediction_column(payload):

    selected = str(
        payload.get("selected_model", "")
    ).strip().lower()

    if selected in {
        "rf",
        "random forest",
        "random_forest",
        "randomforest",
    }:
        return "Pred_RF"

    if selected in {
        "ols",
        "linear",
        "linear regression",
        "linear_regression",
    }:
        return "Pred_OLS"

    if "forest" in selected or selected == "rf":
        return "Pred_RF"

    if "ols" in selected or "linear" in selected:
        return "Pred_OLS"

    return None


# ============================================================
# CDF FAILURE RISK
# ============================================================

def calculate_failure_risk(
    history,
    cv,
    crop,
    district,
    payload,
    predicted_yield,
    prediction_year,
):

    crop_key = training.norm_name(crop)

    district_key = canonical_district_key(
        district
    )

    subset = history[
        (history["Crop_key"] == crop_key)
        & (history["District_key_norm"] == district_key)
    ].copy()

    annual = (
        subset.dropna(subset=["Year", "Yield"])
        .groupby("Year", as_index=False)["Yield"]
        .mean()
    )

    annual["Year"] = annual["Year"].astype(int)

    annual = annual.sort_values(
        "Year"
    ).reset_index(drop=True)

    recent = annual.tail(5).copy()

    baseline_years = (
        recent["Year"].astype(int).tolist()
    )

    if len(recent) < 5:

        return {
            "status": (
                f"Only {len(recent)} historical yield years available; need 5"
            ),
            "baseline_years": baseline_years,
            "found_years": baseline_years,
            "annual_yields": annual,
        }

    five_year_mean = float(
        recent["Yield"].mean()
    )

    threshold = 0.70 * five_year_mean

    prediction_column = selected_prediction_column(
        payload
    )

    if (
        prediction_column is None
        or prediction_column not in cv.columns
    ):

        return {
            "status": "Selected model's CV prediction column is unavailable",
            "baseline_years": baseline_years,
            "found_years": baseline_years,
            "annual_yields": annual,
            "threshold": threshold,
            "five_year_mean": five_year_mean,
            "prediction_column": prediction_column,
        }

    cv_subset = cv[
        (cv["Crop_key"] == crop_key)
        & (cv["District_key_norm"] == district_key)
    ].copy()

    model_season = str(
        payload.get("season", "all")
    ).strip().lower()

    if (
        "Season" in cv_subset.columns
        and model_season not in {"", "all", "nan"}
    ):

        season_matches = cv_subset[
            cv_subset["Season"].astype(str).str.strip().str.lower()
            == model_season
        ]

        if not season_matches.empty:
            cv_subset = season_matches

    cv_subset = cv_subset.dropna(
        subset=["Actual", prediction_column]
    ).copy()

    if cv_subset.empty:

        return {
            "status": "No out-of-sample CV residuals found for this crop-district-model",
            "baseline_years": baseline_years,
            "found_years": baseline_years,
            "annual_yields": annual,
            "threshold": threshold,
            "five_year_mean": five_year_mean,
            "prediction_column": prediction_column,
        }

    errors = (
        cv_subset["Actual"]
        - cv_subset[prediction_column]
    )

    sigma = (
        float(errors.std(ddof=1))
        if len(errors) >= 2
        else np.nan
    )

    if not np.isfinite(sigma) or sigma <= 0:

        return {
            "status": "Not enough valid CV errors to estimate uncertainty",
            "baseline_years": baseline_years,
            "found_years": baseline_years,
            "annual_yields": annual,
            "threshold": threshold,
            "five_year_mean": five_year_mean,
            "prediction_column": prediction_column,
            "cv_error_count": int(len(errors)),
        }

    z_score = (
        threshold - float(predicted_yield)
    ) / sigma

    probability = float(
        norm.cdf(z_score)
    )

    return {
        "status": "Available",
        "baseline_years": baseline_years,
        "found_years": baseline_years,
        "annual_yields": annual,
        "five_year_mean": five_year_mean,
        "threshold": threshold,
        "sigma": sigma,
        "z_score": float(z_score),
        "probability": probability,
        "cv_error_count": int(len(errors)),
        "prediction_column": prediction_column,
        "cv_errors": errors,
    }


# ============================================================
# TWO-PAGE APP
# ============================================================

today = date.today()

prediction_year = today.year

completed_month = last_completed_month(
    today
)

page = st.sidebar.radio(
    "Navigate",
    ["Home", "For nerds"],
    index=0,
)


# ============================================================
# LOAD PROJECT DATA
# ============================================================

try:

    models = load_models(
        str(MODEL_FILE)
    )

    normals = load_normals(
        str(NORMALS_FILE)
    )

    history, cv_predictions = load_risk_data(
        str(HISTORY_FILE),
        str(CV_FILE),
    )

    masks = load_masks()

except Exception as exc:

    st.error(
        f"Could not load project data: {type(exc).__name__}: {exc}"
    )

    st.stop()


# ============================================================
# RESOLVE AVAILABLE CROP-DISTRICT MODELS
# ============================================================

available = []

for target in TARGETS:

    payload = find_model(
        models,
        target["crop"],
        target["district"],
    )

    if payload is not None:

        available.append({
            "crop": target["crop"],
            "district": target["district"],
            "payload": payload,
        })


if not available:

    st.error(
        "None of the configured crop-district models were found."
    )

    st.stop()


# ============================================================
# FIND UNION OF MODEL RAINFALL FEATURES
# ============================================================

all_months = sorted({
    int(feature[1:3])
    for item in available
    for feature in item["payload"].get("features", [])
})


if not all_months:

    st.error(
        "No rainfall features were found in the trained models."
    )

    st.stop()


if completed_month < 1:

    st.error(
        "No fully completed month is available for the prediction year."
    )

    st.stop()


start_date = f"{prediction_year}-01-01"

end_day = calendar.monthrange(
    prediction_year,
    completed_month,
)[1]

end_date = (
    f"{prediction_year}-{completed_month:02d}-{end_day:02d}"
)


# ============================================================
# DOWNLOAD IMD RAINFALL
# ============================================================

try:

    with st.spinner(
        "Loading IMD rainfall and preparing district data..."
    ):

        imd_data = download_current_rainfall(
            start_date,
            end_date,
        )

        values, times, latitudes, longitudes = (
            get_rainfall_array(imd_data)
        )

        district_keys = sorted({
            canonical_district_key(item["district"])
            for item in available
        })

        rainfall_by_district = {
            district_key: extract_district_month_totals(
                imd_data,
                district_key,
                masks,
                all_months,
            )
            for district_key in district_keys
        }

except Exception as exc:

    st.error(
        "Could not download or process IMD rainfall. "
        f"{type(exc).__name__}: {exc}"
    )

    st.stop()


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

prediction_rows = []

prediction_details = {}

rainfall_usage_rows = []

for item in available:

    crop = item["crop"]
    district = item["district"]
    payload = item["payload"]

    district_key = canonical_district_key(
        district
    )

    district_rainfall = rainfall_by_district[
        district_key
    ]

    required_months = [
        int(feature[1:3])
        for feature in payload.get("features", [])
    ]

    audit = {
        "Crop": crop,
        "District": district,
        "Required months": ", ".join(
            calendar.month_name[m]
            for m in required_months
        ),
        "Months actually used": "Not executed",
        "Verification": "Pending",
    }

    if any(
        month > completed_month
        for month in required_months
    ):

        prediction_rows.append({
            "Crop": crop,
            "District": district,
            "Prediction": np.nan,
            "Status": "Waiting for required rainfall months",
        })

        audit["Verification"] = (
            "Skipped: required month not completed"
        )

        rainfall_usage_rows.append(audit)

        continue

    try:

        result = predict_one(
            payload=payload,
            district=district,
            normals=normals,
            rainfall=district_rainfall,
            prediction_year=prediction_year,
        )

        used_months = sorted(
            result["rainfall_details"]["Month"]
            .astype(int)
            .unique()
            .tolist()
        )

        audit["Months actually used"] = ", ".join(
            calendar.month_name[m]
            for m in used_months
        )

        audit["Verification"] = (
            "PASS"
            if used_months == sorted(set(required_months))
            else "CHECK: model features and used months differ"
        )

        rainfall_usage_rows.append(audit)

        prediction_rows.append({
            "Crop": crop,
            "District": district,
            "Prediction": result["prediction"],
            "Trend-only estimate": result["trend_prediction"],
            "Rainfall adjustment": result["rainfall_adjustment"],
            "Status": "Available",
        })

        label = f"{crop} — {district}"

        prediction_details[label] = {
            "result": result,
            "payload": payload,
            "rainfall": district_rainfall,
        }

    except Exception as exc:

        audit["Verification"] = f"ERROR: {exc}"

        rainfall_usage_rows.append(audit)

        prediction_rows.append({
            "Crop": crop,
            "District": district,
            "Prediction": np.nan,
            "Status": f"Unavailable: {exc}",
        })


predictions = pd.DataFrame(
    prediction_rows
)


# ============================================================
# CALCULATE CDF RISK
# ============================================================

risk_rows = []

risk_details = {}

for item in available:

    crop = item["crop"]
    district = item["district"]

    label = f"{crop} — {district}"

    pred_row = predictions[
        (predictions["Crop"] == crop)
        & (predictions["District"] == district)
        & (predictions["Status"] == "Available")
    ]

    if pred_row.empty:

        risk_rows.append({
            "Crop": crop,
            "District": district,
            "Failure probability": np.nan,
            "Status": "Prediction unavailable",
        })

        continue

    predicted = float(
        pred_row.iloc[0]["Prediction"]
    )

    risk = calculate_failure_risk(
        history=history,
        cv=cv_predictions,
        crop=crop,
        district=district,
        payload=item["payload"],
        predicted_yield=predicted,
        prediction_year=prediction_year,
    )

    risk_details[label] = risk

    if risk.get("status") != "Available":

        risk_rows.append({
            "Crop": crop,
            "District": district,
            "Predicted yield": predicted,
            "Failure probability": np.nan,
            "Status": risk.get(
                "status",
                "Risk unavailable",
            ),
        })

        continue

    risk_rows.append({
        "Crop": crop,
        "District": district,
        "Predicted yield": predicted,
        "Latest 5 available years": ", ".join(
            map(str, risk["baseline_years"])
        ),
        "Mean of latest 5 available years": risk["five_year_mean"],
        "Failure threshold (70%)": risk["threshold"],
        "CV error SD": risk["sigma"],
        "Failure probability": risk["probability"],
        "CV residual count": risk["cv_error_count"],
        "Status": "Available",
    })


risk_table = pd.DataFrame(
    risk_rows
)


# ============================================================
# RISK CLASSIFICATION
# ============================================================

def risk_band(probability):

    if pd.isna(probability):
        return "Unavailable"

    if probability >= 0.60:
        return "High risk"

    if probability >= 0.30:
        return "Mid risk"

    return "Low risk"


def risk_explanation(probability):

    if pd.isna(probability):

        return (
            "Risk estimate is unavailable for this crop-district pair."
        )

    if probability >= 0.60:

        return (
            "The model estimates a relatively high chance of yield "
            "falling below the defined threshold."
        )

    if probability >= 0.30:

        return (
            "The model estimates a moderate chance of yield "
            "falling below the defined threshold."
        )

    return (
        "The model estimates a relatively low chance of yield "
        "falling below the defined threshold."
    )


risk_table["Risk level"] = (
    risk_table["Failure probability"].apply(risk_band)
)


# ============================================================
# HOME — MULTILINGUAL LANDING PAGE
# ============================================================

if page == "Home":

    st.title(
        tr("title")
    )

    st.caption(
        f"{prediction_year} {tr('year')}"
    )

    st.subheader(
        tr("outlook")
    )

    available_risks = risk_table[
        (risk_table["Status"] == "Available")
        & risk_table["Failure probability"].notna()
    ]

    if available_risks.empty:

        st.warning(
            tr("no_risk")
        )

    else:

        RISK_COLORS = {
            "High risk": "#dc2626",
            "Mid risk": "#f59e0b",
            "Low risk": "#16a34a",
        }

        RISK_LABELS = {
            "High risk": tr("high"),
            "Mid risk": tr("mid"),
            "Low risk": tr("low"),
        }

        st.markdown(
            """
            <style>

            .crop-card {
                border: 1.5px solid rgba(128,128,128,0.35);
                border-radius: 18px;
                padding: 18px 20px 16px 20px;
                margin-bottom: 18px;
                background: rgba(128,128,128,0.06);
                position: relative;
            }

            .crop-card.featured {
                border: 3px solid #5b21b6;
                background: #5b21b6;
                color: #ffffff;
                padding: 22px 24px 20px 24px;
            }

            .crop-card.featured p,
            .crop-card.featured span.crop-unit {
                color: #ffffff;
            }

            .crop-card.featured .crop-label {
                opacity: 0.85;
            }

            .crop-card.featured .crop-title {
                font-size: 1.3rem;
            }

            .crop-card.featured .crop-yield {
                font-size: 2.3rem;
            }

            .crop-badge {
                display: inline-block;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                padding: 3px 10px;
                border-radius: 6px;
                background: #ffffff;
                color: #5b21b6;
                margin-bottom: 8px;
            }

            .crop-title {
                font-size: 1.15rem;
                font-weight: 700;
                margin: 0;
            }

            .crop-yield {
                font-size: 1.9rem;
                font-weight: 700;
                margin: 8px 0 0 0;
            }

            .crop-unit {
                font-size: 0.85rem;
                opacity: 0.7;
            }

            .crop-label {
                font-size: 0.8rem;
                opacity: 0.7;
                margin-top: 10px;
            }

            .risk-pill {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                font-weight: 700;
                font-size: 0.9rem;
                padding: 4px 12px;
                border-radius: 999px;
                color: #fff;
            }

            .risk-dot {
                width: 10px;
                height: 10px;
                border-radius: 50%;
                background: #fff;
                display: inline-block;
            }

            </style>
            """,
            unsafe_allow_html=True,
        )

        cols = st.columns(
            min(3, len(available_risks))
        )

        for index, (_, row) in enumerate(
            available_risks.iterrows()
        ):

            level = row["Risk level"]

            color = RISK_COLORS.get(
                level,
                "#6b7280",
            )

            translated_level = RISK_LABELS.get(
                level,
                tr("unavailable"),
            )

            language = st.session_state.language

            crop_name = TRANSLATIONS[language]["crop"].get(
                row["Crop"],
                row["Crop"],
            )

            district_name = TRANSLATIONS[language]["district"].get(
                row["District"],
                row["District"],
            )

            with cols[index % len(cols)]:

                card_html = (
                    '<div class="crop-card">'

                    f'<p class="crop-title">'
                    f'{crop_name} · {district_name}'
                    f'</p>'

                    f'<p class="crop-yield">'
                    f'{row["Predicted yield"]:.3f} '
                    f'<span class="crop-unit">tons/ha</span>'
                    f'</p>'

                    f'<p class="crop-label">'
                    f'{tr("predicted")}'
                    f'</p>'

                    f'<span class="risk-pill" '
                    f'style="background:{color};">'

                    f'<span class="risk-dot"></span>'
                    f'{translated_level}'
                    f'</span>'

                    f'<p class="crop-label">'
                    f'{row["Failure probability"]:.1%} '
                    f'{tr("failure")}'
                    f'</p>'

                    '</div>'
                )

                st.markdown(
                    card_html,
                    unsafe_allow_html=True,
                )

    st.divider()

    st.caption(
        tr("risk_explanation")
    )

    st.caption(
        tr("technical_link")
    )


# ============================================================
# FOR NERDS — TECHNICAL EXPLORER (ENGLISH ONLY)
# ============================================================

else:

    st.title("🔬 Technical explorer")

    st.caption(
        "Inspect the rainfall inputs, historical yield data, prediction "
        "components, cross-validation uncertainty and CDF risk calculation."
    )

    pair_options = [
        f"{item['crop']} — {item['district']}"
        for item in available
    ]

    selected_pair = st.selectbox(
        "Select crop–district combination",
        pair_options,
        key="nerd_pair_selector",
    )

    selected_item = next(
        item for item in available
        if f"{item['crop']} — {item['district']}" == selected_pair
    )

    crop = selected_item["crop"]
    district = selected_item["district"]
    payload = selected_item["payload"]

    details = prediction_details.get(
        selected_pair
    )

    risk = risk_details.get(
        selected_pair,
        {},
    )

    selected_prediction = predictions[
        (predictions["Crop"] == crop)
        & (predictions["District"] == district)
    ].iloc[0]

    selected_risk_row = risk_table[
        (risk_table["Crop"] == crop)
        & (risk_table["District"] == district)
    ].iloc[0]

    st.subheader(
        f"{crop} in {district}"
    )

    if selected_prediction["Status"] != "Available":

        st.error(
            f"Prediction unavailable: {selected_prediction['Status']}"
        )

        st.stop()

    predicted_yield = float(
        selected_prediction["Prediction"]
    )

    probability = selected_risk_row.get(
        "Failure probability",
        np.nan,
    )

    band = risk_band(probability)

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Predicted yield",
        f"{predicted_yield:.4f} tons/ha",
    )

    metric2.metric(
        "Risk category",
        band,
    )

    metric3.metric(
        "Failure probability",
        f"{probability:.1%}"
        if pd.notna(probability)
        else "Unavailable",
    )

    metric4.metric(
        "Latest 5-year mean",
        f"{risk['five_year_mean']:.4f} tons/ha"
        if risk.get("status") == "Available"
        else "Unavailable",
    )

    st.info(
        risk_explanation(probability)
    )

    # --------------------------------------------------------
    # 1. HISTORICAL CROP YIELD
    # --------------------------------------------------------

    st.divider()

    st.header(
        "1. Historical crop yield"
    )

    crop_key = training.norm_name(crop)

    district_key = canonical_district_key(
        district
    )

    history_pair = history[
        (history["Crop_key"] == crop_key)
        & (history["District_key_norm"] == district_key)
    ].copy()

    annual_yield = (
        history_pair.dropna(
            subset=["Year", "Yield"]
        )
        .groupby("Year", as_index=False)["Yield"]
        .mean()
        .sort_values("Year")
    )

    annual_yield["Year"] = (
        annual_yield["Year"].astype(int)
    )

    annual_yield["Yield (tons/ha)"] = (
        annual_yield["Yield"]
    )

    if not annual_yield.empty:

        hist_fig = px.bar(
            annual_yield,
            x="Year",
            y="Yield (tons/ha)",
            title=f"{crop} yield history — {district}",
            hover_data={"Yield": ":.4f"},
        )

        hist_fig.update_layout(
            xaxis=dict(dtick=1)
        )

        st.plotly_chart(
            hist_fig,
            use_container_width=True,
        )

        recent_years = (
            risk.get("baseline_years", [])
            if risk.get("status") == "Available"
            else annual_yield.tail(5)["Year"].tolist()
        )

        annual_display = annual_yield[
            ["Year", "Yield (tons/ha)"]
        ].copy()

        annual_display["Used in 5-year baseline"] = (
            annual_display["Year"].isin(recent_years)
        )

        st.dataframe(
            annual_display,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.warning(
            "No historical yield rows were found for this pair."
        )

    # --------------------------------------------------------
    # 2. RAINFALL INPUTS
    # --------------------------------------------------------

    st.divider()

    st.header(
        "2. Rainfall inputs"
    )

    rainfall_detail = (
        details["result"]["rainfall_details"].copy()
    )

    rainfall_detail["Month name"] = (
        rainfall_detail["Month"].map(
            lambda month: calendar.month_name[int(month)]
        )
    )

    rainfall_display = rainfall_detail[
        [
            "Month",
            "Month name",
            "Rainfall_mm",
            "Normal_mm",
            "Departure_pct",
        ]
    ].rename(columns={
        "Rainfall_mm": "Current rainfall (mm)",
        "Normal_mm": "Historical normal (mm)",
        "Departure_pct": "Departure from normal (%)",
    })

    st.caption(
        "Only months listed in this crop-district model's feature set are used "
        "for its prediction. Departure is calculated against the saved "
        "district-month rainfall normal."
    )

    st.dataframe(
        rainfall_display.style.format({
            "Current rainfall (mm)": "{:.2f}",
            "Historical normal (mm)": "{:.2f}",
            "Departure from normal (%)": "{:+.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    rainfall_fig = px.bar(
        rainfall_display,
        x="Month name",
        y="Departure from normal (%)",
        title="Rainfall departure for model input months",
    )

    rainfall_fig.add_hline(
        y=0,
        line_dash="dash",
    )

    st.plotly_chart(
        rainfall_fig,
        use_container_width=True,
    )

    # Full district monthly rainfall series.

    st.subheader(
        "District monthly rainfall totals"
    )

    district_rain = rainfall_by_district[
        district_key
    ].copy()

    district_rain["Month name"] = (
        district_rain["Month"].map(
            lambda month: calendar.month_name[int(month)]
        )
    )

    district_normals = normals[
        normals["District_key"] == district_key
    ][["Month", "Normal_mm"]]

    district_rain = district_rain.merge(
        district_normals,
        on="Month",
        how="left",
    )

    district_rain["Departure_pct"] = np.where(
        district_rain["Normal_mm"] > 0,
        (
            (district_rain["Rainfall_mm"] - district_rain["Normal_mm"])
            / district_rain["Normal_mm"]
        ) * 100.0,
        np.nan,
    )

    district_rain_display = district_rain[
        [
            "Month",
            "Month name",
            "Rainfall_mm",
            "Normal_mm",
            "Departure_pct",
            "Valid_grid_cells",
        ]
    ].rename(columns={
        "Rainfall_mm": "Rainfall (mm)",
        "Normal_mm": "Normal (mm)",
        "Departure_pct": "Departure (%)",
        "Valid_grid_cells": "Valid grid cells",
    })

    st.dataframe(
        district_rain_display.style.format({
            "Rainfall (mm)": "{:.2f}",
            "Normal (mm)": "{:.2f}",
            "Departure (%)": "{:+.1f}%",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # 3. PREDICTION DETAILS
    # --------------------------------------------------------

    st.divider()

    st.header(
        "3. Yield prediction"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Trend-only estimate",
        f"{details['result']['trend_prediction']:.4f} tons/ha",
    )

    c2.metric(
        "Rainfall adjustment",
        f"{details['result']['rainfall_adjustment']:+.4f} tons/ha",
    )

    c3.metric(
        "Final prediction",
        f"{predicted_yield:.4f} tons/ha",
    )

    st.write(
        f"Selected algorithm: **{payload.get('selected_model', 'Unknown')}** · "
        f"CV MAE: **{payload.get('cv_mae', np.nan):.4f} tons/ha** · "
        f"Skill vs trend: **{payload.get('skill_vs_trend', np.nan):.3f}**"
    )

    components = pd.DataFrame({
        "Component": [
            "Trend-only estimate",
            "Rainfall adjustment",
            "Final prediction",
        ],
        "Yield (tons/ha)": [
            details["result"]["trend_prediction"],
            details["result"]["rainfall_adjustment"],
            predicted_yield,
        ],
    })

    st.dataframe(
        components,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # 4. CDF FAILURE RISK
    # --------------------------------------------------------

    st.divider()

    st.header(
        "4. CDF-based failure risk"
    )

    if risk.get("status") != "Available":

        st.warning(
            f"CDF risk unavailable: {risk.get('status', 'No risk data')}"
        )

    else:

        threshold = float(
            risk["threshold"]
        )

        sigma = float(
            risk["sigma"]
        )

        mean5 = float(
            risk["five_year_mean"]
        )

        z_score = float(
            risk["z_score"]
        )

        r1, r2, r3, r4 = st.columns(4)

        r1.metric(
            "5-year mean",
            f"{mean5:.4f} tons/ha",
        )

        r2.metric(
            "Failure threshold (70%)",
            f"{threshold:.4f} tons/ha",
        )

        r3.metric(
            "CV residual SD (σ)",
            f"{sigma:.4f} tons/ha",
        )

        r4.metric(
            "Z-score",
            f"{z_score:.3f}",
        )

        st.markdown(
            r"$$T = 0.70 \times \overline{Y}_{\mathrm{latest\ 5\ years}}$$",
            width="stretch",
        )

        st.space("medium")

        st.markdown(
            r"$$P(\mathrm{failure}) = "
            r"\Phi\left(\frac{T-\hat{Y}}{\sigma_{CV}}\right)$$"
        )

        # Modelled yield distribution.


        # Modelled yield distribution


        # Modelled yield distribution

        x_min = min(threshold, predicted_yield) - 4 * sigma
        x_max = max(threshold, predicted_yield) + 4 * sigma

        x_values = np.linspace(x_min, x_max, 500)

        pdf_values = norm.pdf(
            x_values,
            loc=predicted_yield,
            scale=sigma,
        )

        left_mask = x_values <= threshold

        cdf_fig = go.Figure()

        # Failure probability shaded region
        cdf_fig.add_trace(go.Scatter(
            x=x_values[left_mask],
            y=pdf_values[left_mask],
            mode="lines",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor="rgba(239,68,68,0.20)",
            name=f"Failure region ({probability:.1%})",
        ))

        # Main probability distribution curve
        cdf_fig.add_trace(go.Scatter(
            x=x_values,
            y=pdf_values,
            mode="lines",
            line=dict(color="#3B82F6", width=2.5),
            name="Yield distribution",
        ))

        # Vertical markers using shapes (NO annotations)
        cdf_fig.add_shape(
            type="line",
            x0=threshold,
            x1=threshold,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#EF4444", width=2, dash="dash"),
        )

        cdf_fig.add_shape(
            type="line",
            x0=predicted_yield,
            x1=predicted_yield,
            y0=0,
            y1=1,
            yref="paper",
            line=dict(color="#16A34A", width=2),
        )

        # Legend entries for the vertical markers
        cdf_fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="#EF4444", width=2, dash="dash"),
            name="Failure threshold",
        ))

        cdf_fig.add_trace(go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="#16A34A", width=2),
            name="Predicted yield",
        ))

        cdf_fig.update_layout(
            title=dict(
                text="Yield failure distribution",
                x=0.02,
                xanchor="left",
                y=0.97,
                font=dict(size=15),
            ),

            height=340,
            autosize=True,

            # Put legend BELOW the chart, away from the title.
            legend=dict(
                orientation="h",
                x=0,
                xanchor="left",
                y=-0.28,
                yanchor="top",
                font=dict(size=10),
            ),

            margin=dict(
                l=15,
                r=15,
                t=55,
                b=105,
            ),

            xaxis=dict(
                title="Yield (tons/ha)",
                automargin=True,
                fixedrange=True,
                zeroline=False,
            ),

            yaxis=dict(
                title=None,
                showticklabels=False,
                showgrid=True,
                zeroline=False,
                fixedrange=True,
            ),

            showlegend=True,
        )

        st.plotly_chart(
            cdf_fig,
            use_container_width=True,
            config={
                "responsive": True,
                "displayModeBar": False,
                "scrollZoom": False,
            },
        )

    # --------------------------------------------------------
    # 5. MODEL AND DATA AUDIT
    # --------------------------------------------------------

    st.divider()

    st.header(
        "5. Model and data audit"
    )

    st.write(
        "**Model rainfall features:**",
        payload.get("features", []),
    )

    st.write(
        "**Prediction year:**",
        prediction_year,
    )

    st.write(
        "**Last complete rainfall month:**",
        calendar.month_name[completed_month],
    )

    st.write(
        "**Historical baseline years:**",
        risk.get("baseline_years", []),
    )

    st.write(
        "**Model season:**",
        payload.get("season", "all"),
    )

    selected_audit = pd.DataFrame(
        rainfall_usage_rows
    )

    selected_audit = selected_audit[
        (selected_audit["Crop"] == crop)
        & (selected_audit["District"] == district)
    ]

    st.dataframe(
        selected_audit,
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download this crop-district's historical yield CSV",
        annual_yield[
            ["Year", "Yield (tons/ha)"]
        ].to_csv(index=False).encode("utf-8"),
        file_name=(
            f"{crop.lower()}_{district.lower()}_yield_history.csv"
        ),
        mime="text/csv",
    )

    st.download_button(
        "Download this crop-district's rainfall CSV",
        district_rain_display.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            f"{district.lower()}_{prediction_year}_rainfall.csv"
        ),
        mime="text/csv",
    )

    # --------------------------------------------------------
    # 6. HOW THIS SYSTEM WORKS
    # --------------------------------------------------------

    st.divider()

    st.header(
        "6. How this system works"
    )

    st.markdown("""
# Crop Yield Prediction – Methodology Summary

**1. Historical yield data**

The yield dataset is grouped by crop, district and year. Duplicate seasonal records are consolidated into one annual mean yield, and the latest five available years are selected.

**2. Rainfall data**

Daily IMD gridded rainfall is downloaded up to the latest completed month. Grid cells are mapped to district boundaries, and daily rainfall is aggregated into monthly district totals. Each model uses only its required months.

**3. Rainfall departure**

For each required month:

`Departure (%) = ((Current rainfall − Historical normal) / Historical normal) × 100`

Positive values indicate wetter-than-normal conditions, while negative values indicate drier-than-normal conditions.

**4. Yield model**

The final prediction combines a time-trend estimate and a rainfall-model adjustment:

`Predicted yield = Trend estimate + Rainfall adjustment`

The saved OLS or Random Forest model predicts the rainfall adjustment using the required monthly rainfall departures.

**5. CDF risk estimate**

The failure threshold is 70% of the latest-five-year mean yield. Chronological out-of-sample cross-validation residuals (`Actual − CV prediction`) provide an uncertainty estimate through their sample standard deviation. A Normal CDF estimates the probability of falling below the failure threshold.

**6. Public-facing categories**

- **Low risk:** Probability below 30%
- **Mid risk:** Probability from 30% to below 60%
- **High risk:** Probability of 60% or more

These are project-defined presentation categories, not official government classifications.

**7. Research paper and month selection**

Our methodology is inspired by the research paper:

[Study on Effect of Rainfall Variability on Crop Productivity of Tur (Arhar) and Cotton Crops for Various Districts of Maharashtra, India (2023)](https://journalijecc.com/index.php/IJECC/article/view/2468/4871)

The paper examines the relationship between monthly rainfall variability and crop productivity across Maharashtra districts.

- **Crop-specific selection:** Rainfall months are considered in relation to different crop growth stages, such as sowing, vegetative growth, flowering and maturity.
- **District-specific selection:** Rainfall-yield relationships differ between districts, so the same months are not necessarily relevant everywhere.
- **Statistical analysis:** The paper uses rainfall departures, detrending, correlation analysis and Student's t-test to identify statistically significant rainfall-yield relationships.
- **Application in our project:** This provides the rationale for using different monthly rainfall features for different crop-district combinations instead of applying one common set of months to every model.

The paper directly studies Tur and Cotton; applying this approach to additional crops is an extension of its methodology.
    """)


# ============================================================
# SHARED FOOTER
# ============================================================

st.divider()

st.caption(
    "Maharashtra Crop Yield Monitor · Yield units: tons/ha · "
    "Rainfall normals are the district-month normals saved by the "
    "research pipeline, not necessarily the official 1961–2010 IMD normals. "
    "Predictions are estimates, not official yield measurements."
)
