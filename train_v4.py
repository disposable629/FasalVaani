#!/usr/bin/env python3
"""
Maharashtra rainfall-yield research pipeline (v3).

What changed vs v2
------------------
1. Duplicate seasons collapsed: rows identical across Season labels are deduped
   (Season -> "All"), so each crop-district is ONE series, not six copies.
2. District names are mapped through an alias table (Aurangabad /
   Chhatrapati Sambhajinagar, Osmanabad / Dharashiv, Ahmednagar / Ahilyanagar,
   Buldana, Raigarh, ...) on BOTH the polygons and the yield CSV. Unmatched
   names are printed and saved.
3. Districts with no grid centre inside them (e.g. Mumbai) fall back to the
   nearest IMD grid cell.
4. Agricultural-year alignment: Jun-Dec rainfall comes from year Y, Jan-May from
   year Y+1 (auto-detected from "1997-98"-style year labels).
5. Crop-specific candidate rainfall months (GENERIC assumptions, editable via
   --crop-months-csv, disable with --no-crop-window). Fewer spurious months.
6. Yield trend is modelled explicitly. Prediction = linear trend + rainfall
   model on the trend residual. Baselines: trend-only and mean-only.
7. Every fold is scored, including folds where no month passes selection (those
   fall back to the trend prediction). Skill = 1 - MAE_model / MAE_trend.
   Only series with skill >= --min-skill AND a good win-rate vs trend are
   labelled "Skillful" and saved.
8. Speed: vectorised district masks, 100-tree forests, skip series with no
   significant month, parallel over series.

IMPORTANT
- Crop month windows are generic assumptions, NOT verified district calendars.
- IMD normals use the years in your GRD folder, not 1961-2010.
- Boundary file must be the ORIGINAL district-level polygons.
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import pandas as pd
import shapely
from joblib import Parallel, delayed
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
MAJOR_CROPS_RAW = {
    "soyabean": "Soyabean", "soybean": "Soyabean",
    "cotton": "Cotton", "cotton (lint)": "Cotton",
    "sugarcane": "Sugarcane",
    "tur": "Tur", "arhar": "Tur", "arhar/tur": "Tur", "pigeonpea": "Tur",
    "maize": "Maize", "rice": "Rice",
    "jowar": "Jowar", "sorghum": "Jowar",
    "gram": "Gram", "chickpea": "Gram",
    "wheat": "Wheat",
    "bajra": "Bajra", "pearl millet": "Bajra",
    "urad": "Urad", "udid": "Urad", "black gram": "Urad",
    "moong": "Moong", "mung": "Moong", "green gram": "Moong",
    "groundnut": "Groundnut",
}
MAJOR_CROPS = {
    re.sub(r"[^a-z0-9]+", " ", k.lower()).strip(): v for k, v in MAJOR_CROPS_RAW.items()
}

# Generic agricultural-year windows (month numbers; Jan-May = following calendar
# year when agri-year alignment is on). ASSUMPTIONS - replace with verified
# calendars through --crop-months-csv (columns: Crop, Months e.g. "6;7;8;9").
CROP_MONTHS_DEFAULT = {
    "Soyabean": [6, 7, 8, 9, 10],
    "Cotton": [6, 7, 8, 9, 10, 11, 12],
    "Tur": [6, 7, 8, 9, 10, 11, 12, 1],
    "Maize": [6, 7, 8, 9, 10],
    "Rice": [6, 7, 8, 9, 10],
    "Bajra": [6, 7, 8, 9, 10],
    "Urad": [6, 7, 8, 9],
    "Moong": [6, 7, 8, 9],
    "Groundnut": [6, 7, 8, 9, 10],
    "Jowar": [6, 7, 8, 9, 10, 11, 12, 1, 2],
    "Gram": [9, 10, 11, 12, 1, 2],
    "Wheat": [9, 10, 11, 12, 1, 2],
    "Sugarcane": list(range(1, 13)),
}

# District-name aliases (normalised -> canonical). Canonical = older name.
DISTRICT_ALIASES = {
    "chhatrapati sambhajinagar": "aurangabad",
    "chhatrapati sambhaji nagar": "aurangabad",
    "dharashiv": "osmanabad",
    "ahilyanagar": "ahmednagar",
    "ahilya nagar": "ahmednagar",
    "ahmadnagar": "ahmednagar",
    "buldana": "buldhana",
    "raigarh": "raigad",
    "gondiya": "gondia",
    "bid": "beed",
    "sholapur": "solapur",
    "yeotmal": "yavatmal",
    "nasik": "nashik",
    "wasim": "washim",
}

NWIC_CRS = (
    "+proj=lcc +lat_1=12.4729444 +lat_2=35.17280555 "
    "+lat_0=24 +lon_0=80 +x_0=4000000 +y_0=4000000 "
    "+datum=WGS84 +units=m +no_defs"
)

NY, NX = 129, 135
LON0, LAT0, STEP = 66.5, 6.5, 0.25
NODATA_LIMIT = -900

FDR_Q = 0.05          # BH threshold for month selection inside each training fold
MAX_FEATURES = 3      # keep at most this many months per model
MIN_RECORDS = 12
RF_TREES = 100


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def norm_name(x):
    return re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()


def canon_key(x):
    n = norm_name(x)
    return DISTRICT_ALIASES.get(n, n)


def find_col(df, candidates, required=True):
    lookup = {norm_name(c): c for c in df.columns}
    for candidate in candidates:
        key = norm_name(candidate)
        if key in lookup:
            return lookup[key]
    if required:
        raise ValueError(f"Missing one of columns {candidates}. CSV columns: {list(df.columns)}")
    return None


def parse_ag_year(value):
    """First calendar year from '1997-98', '1997/1998', or '1997'."""
    m = re.search(r"(19|20)\d{2}", str(value))
    return int(m.group()) if m else np.nan


def month_col(m):
    return f"M{m:02d}_departure"


# --------------------------------------------------------------------------
# Rainfall
# --------------------------------------------------------------------------
def read_grd(path, year):
    n_days = 366 if pd.Timestamp(year=year, month=12, day=31).dayofyear == 366 else 365
    raw = np.fromfile(path, dtype="<f4")
    expected = n_days * NY * NX
    if raw.size != expected:
        if raw.size == 366 * NY * NX:
            n_days = 366
        elif raw.size == 365 * NY * NX:
            n_days = 365
        else:
            raise ValueError(
                f"{path}: {raw.size} float values; expected {365*NY*NX} or {366*NY*NX}"
            )
    arr = raw.reshape(n_days, NY, NX).astype("float32", copy=False)
    arr[arr < NODATA_LIMIT] = np.nan
    return arr


def find_grd_files(grd_dir):
    found = {}
    for p in Path(grd_dir).glob("*.grd"):
        m = re.search(r"(19|20)\d{2}", p.stem)
        if m:
            found[int(m.group())] = p
    if not found:
        raise FileNotFoundError(f"No annual .grd files with year in filename in {grd_dir}")
    return found


def load_districts(path, state_col=None, district_col=None):
    g = gpd.read_file(path)
    if g.crs is None:
        g = g.set_crs(NWIC_CRS, allow_override=True)
    b = g.total_bounds
    if max(abs(b[0]), abs(b[2])) > 180 or max(abs(b[1]), abs(b[3])) > 90:
        g = g.set_crs(NWIC_CRS, allow_override=True)
    g = g.to_crs("EPSG:4326")

    if state_col is None:
        for c in g.columns:
            if c != g.geometry.name and (
                g[c].astype(str).str.strip().str.lower() == "maharashtra"
            ).any():
                state_col = c
                break
    if state_col is None or state_col not in g.columns:
        raise ValueError("Cannot identify state column. Pass --state-col explicitly.")

    g = g[g[state_col].astype(str).str.strip().str.lower() == "maharashtra"].copy()
    if g.empty:
        raise ValueError("No Maharashtra district polygons found.")

    if district_col is None:
        cols = {norm_name(c): c for c in g.columns}
        for c in ["district_name", "district", "dist_name", "district_n", "name"]:
            if norm_name(c) in cols:
                district_col = cols[norm_name(c)]
                break
    if district_col is None or district_col not in g.columns:
        raise ValueError("Cannot identify district column. Pass --district-col explicitly.")

    g["_district_norm"] = g[district_col].map(canon_key)
    g = g[[district_col, "_district_norm", "geometry"]].dissolve(by="_district_norm", as_index=False)
    g["District"] = g[district_col].astype(str).str.strip()
    return g[["District", "_district_norm", "geometry"]]


def make_district_masks(districts):
    lons = LON0 + np.arange(NX) * STEP
    lats = LAT0 + np.arange(NY) * STEP
    xx, yy = np.meshgrid(lons, lats)
    fx, fy = xx.ravel(), yy.ravel()
    pts = shapely.points(fx, fy)
    masks, fallback = {}, []
    for _, row in districts.iterrows():
        geom = row.geometry
        minx, miny, maxx, maxy = geom.bounds
        cand = np.where((fx >= minx) & (fx <= maxx) & (fy >= miny) & (fy <= maxy))[0]
        idx = np.array([], dtype=int)
        if len(cand):
            idx = cand[np.asarray(shapely.covers(geom, pts[cand]))]
        if len(idx) == 0:
            c = geom.representative_point()
            j = min(max(int(round((c.x - LON0) / STEP)), 0), NX - 1)
            i = min(max(int(round((c.y - LAT0) / STEP)), 0), NY - 1)
            idx = np.array([i * NX + j])
            fallback.append(row["District"])
        masks[row["_district_norm"]] = {"name": row["District"], "indices": idx}
    if fallback:
        print("Nearest-grid-cell fallback used for:", fallback)
    return masks


def extract_monthly_rainfall(grd_files, masks):
    records = []
    for year, path in sorted(grd_files.items()):
        print(f"Reading {path.name}")
        arr = read_grd(path, year)
        day = 0
        for month in range(1, 13):
            days = pd.Period(f"{year}-{month:02d}").days_in_month
            month_arr = arr[day:day + days]
            day += days
            cell_totals = np.nansum(month_arr, axis=0).reshape(-1)
            cell_totals[np.isnan(month_arr).all(axis=0).reshape(-1)] = np.nan
            for key, info in masks.items():
                vals = cell_totals[info["indices"]]
                valid = vals[np.isfinite(vals)]
                records.append({
                    "District_key": key, "District": info["name"],
                    "Year": year, "Month": month,
                    "Rainfall_mm": float(np.mean(valid)) if len(valid) else np.nan,
                })
    rain = pd.DataFrame(records)
    normals = (
        rain.groupby(["District_key", "Month"])["Rainfall_mm"]
        .mean().rename("Normal_mm").reset_index()
    )
    rain = rain.merge(normals, on=["District_key", "Month"], how="left")
    rain["Rainfall_Departure_pct"] = np.where(
        rain["Normal_mm"] > 0,
        (rain["Rainfall_mm"] - rain["Normal_mm"]) / rain["Normal_mm"] * 100.0,
        np.nan,
    )
    return rain, normals


# --------------------------------------------------------------------------
# Yield data
# --------------------------------------------------------------------------
def load_yield_data(csv_path, collapse_seasons=True):
    df = pd.read_csv(csv_path)
    cols = {
        "district": find_col(df, ["District"]),
        "crop": find_col(df, ["Crop"]),
        "year": find_col(df, ["Agricultural_Year", "Crop_Year", "Year"]),
        "yield": find_col(df, ["Yield_tonnes_per_ha", "Yield", "Productivity", "Yield_kg_per_ha"]),
        "area": find_col(df, ["Area_ha", "Area"], required=False),
        "state": find_col(df, ["State"], required=False),
        "season": find_col(df, ["Season"], required=False),
    }
    if cols["state"]:
        df = df[df[cols["state"]].astype(str).str.strip().str.lower() == "maharashtra"].copy()

    df["Crop"] = df[cols["crop"]].map(norm_name).map(MAJOR_CROPS)
    df = df[df["Crop"].notna()].copy()

    raw_year = df[cols["year"]].astype(str)
    agri_like = bool(
        raw_year.str.contains(r"(?:19|20)\d{2}\s*[-/]\s*\d{2}", regex=True).mean() > 0.5
    )

    df["District_name"] = df[cols["district"]].astype(str).str.strip()
    df["District_key"] = df["District_name"].map(canon_key)
    df["Year"] = df[cols["year"]].map(parse_ag_year)
    df["Yield"] = pd.to_numeric(df[cols["yield"]], errors="coerce")
    df["Area_ha"] = pd.to_numeric(df[cols["area"]], errors="coerce") if cols["area"] else np.nan
    df["Season"] = df[cols["season"]].astype(str).str.strip() if cols["season"] else "All"
    df = df.dropna(subset=["Year", "Yield"])
    df["Year"] = df["Year"].astype(int)

    df = df.groupby(["Crop", "District_key", "Year", "Season"], as_index=False).agg(
        District=("District_name", "first"),
        Yield=("Yield", "mean"),
        Area_ha=("Area_ha", "sum"),
    )

    if collapse_seasons:
        before = len(df)
        df = df.sort_values(["Crop", "District_key", "Year", "Season"])
        df = df.drop_duplicates(subset=["Crop", "District_key", "Year", "Yield"], keep="first")
        if not df.duplicated(subset=["Crop", "District_key", "Year"]).any():
            df["Season"] = "All"
        print(f"Season dedupe: {before} -> {len(df)} rows; "
              f"seasons left: {sorted(df['Season'].unique())}")

    df.attrs["agri_year"] = agri_like
    return df


def make_wide_dataset(yields, rain, agri):
    rain = rain.copy()
    # Agricultural year Y = Jun(Y)..May(Y+1)
    rain["AgYear"] = np.where(rain["Month"] <= 5, rain["Year"] - 1, rain["Year"]) if agri else rain["Year"]
    wide = rain.pivot_table(
        index=["District_key", "AgYear"], columns="Month",
        values="Rainfall_Departure_pct", dropna=False,
    )
    wide.columns = [month_col(int(m)) for m in wide.columns]
    wide = wide.reset_index().rename(columns={"AgYear": "Year"})
    return yields.merge(wide, on=["District_key", "Year"], how="inner")


def load_crop_months(path, use_window=True):
    if not use_window:
        return {c: list(range(1, 13)) for c in CROP_MONTHS_DEFAULT}
    months = {k: list(v) for k, v in CROP_MONTHS_DEFAULT.items()}
    if path:
        df = pd.read_csv(path)
        ccol, mcol = find_col(df, ["Crop"]), find_col(df, ["Months"])
        for _, r in df.iterrows():
            key = next((c for c in months if norm_name(c) == norm_name(r[ccol])), str(r[ccol]).strip())
            months[key] = sorted({int(x) for x in re.split(r"[;, ]+", str(r[mcol]).strip()) if x})
    return months


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
def detrend(values, years):
    y = np.asarray(values, dtype=float)
    x = np.asarray(years, dtype=float)
    good = np.isfinite(y) & np.isfinite(x)
    out = np.full(len(y), np.nan)
    if good.sum() < 3:
        return out
    xc = x - x[good].mean()
    coef = np.polyfit(xc[good], y[good], 1)
    out[good] = y[good] - np.polyval(coef, xc[good])
    return out


def bh_qvalues(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    ps = p[order]
    m = len(ps)
    q_sorted = np.minimum.accumulate((ps * m / np.arange(1, m + 1))[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def correlation_table(merged, crop_months):
    rows = []
    for keys, group in merged.groupby(["Crop", "District", "Season"]):
        group = group.sort_values("Year")
        if len(group) < 8:
            continue
        yrs = group["Year"].to_numpy(float)
        ydt = detrend(group["Yield"].to_numpy(), yrs)
        for month in crop_months.get(keys[0], range(1, 13)):
            xdt = detrend(group[month_col(month)].to_numpy(float), yrs)
            valid = np.isfinite(xdt) & np.isfinite(ydt)
            n = int(valid.sum())
            if n < 6 or np.std(xdt[valid]) == 0 or np.std(ydt[valid]) == 0:
                continue
            r, p = pearsonr(xdt[valid], ydt[valid])
            rows.append({"Crop": keys[0], "District": keys[1], "Season": keys[2],
                         "Month": month, "N": n, "Pearson_r": r, "p_value": p})
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_value_BH"] = bh_qvalues(result["p_value"].to_numpy())
    result["Significant_95"] = result["q_value_BH"] < 0.05
    result["Significant_99"] = result["q_value_BH"] < 0.01
    result["Direction"] = np.where(result["Pearson_r"] > 0, "Positive", "Negative")
    return result.sort_values(["Crop", "District", "Season", "Month"])


def select_features(train, months, q_thresh=FDR_Q, max_features=MAX_FEATURES):
    yrs = train["Year"].to_numpy(float)
    y = detrend(train["Yield"].to_numpy(), yrs)
    scored = []
    for m in months:
        c = month_col(m)
        x = detrend(train[c].to_numpy(float), yrs)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 6 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
            continue
        r, p = pearsonr(x[ok], y[ok])
        scored.append((c, p, abs(r)))
    if not scored:
        return []
    scored.sort(key=lambda z: z[1])
    q = bh_qvalues([z[1] for z in scored])
    sel = [(scored[i][0], scored[i][2]) for i in range(len(scored)) if q[i] < q_thresh]
    sel.sort(key=lambda t: -t[1])
    return [c for c, _ in sel[:max_features]]


# --------------------------------------------------------------------------
# Modelling
# --------------------------------------------------------------------------
def fit_trend(years, y):
    x0 = float(np.mean(years))
    if len(y) < 3:
        return (0.0, float(np.mean(y)), x0)
    slope, intercept = np.polyfit(np.asarray(years, float) - x0, y, 1)
    return (float(slope), float(intercept), x0)


def predict_trend(trend, years):
    slope, intercept, x0 = trend
    return intercept + slope * (np.asarray(years, float) - x0)


def make_model(name):
    if name == "OLS":
        return make_pipeline(StandardScaler(), LinearRegression())
    return RandomForestRegressor(
        n_estimators=RF_TREES, min_samples_leaf=2, max_features=1.0,
        random_state=42, n_jobs=1,
    )


def expanding_splits(n, min_train=8, test_size=2):
    splits, start = [], min_train
    while start < n:
        end = min(start + test_size, n)
        if end - start >= 1:
            splits.append((np.arange(0, start), np.arange(start, end)))
        start = end
    return splits


def data_flags(y, mae_trend=None):
    flags = []
    mean, med = float(np.mean(y)), float(np.median(y))
    if mean > 0 and np.std(y) / mean < 0.03:
        flags.append("near_constant")
    if med > 0 and float(np.max(y)) / med > 5:
        flags.append("outlier_spike")
    if mae_trend is not None and mean > 0 and mae_trend / mean > 0.5:
        flags.append("high_relative_error")
    return ";".join(flags)


def evaluate_series(group, months, min_skill, min_win_rate):
    """Returns (summary_dict, point_prediction_rows, model_payload_or_None)."""
    group = group.sort_values("Year").reset_index(drop=True)
    cand_cols = [month_col(m) for m in months]
    group = group.dropna(subset=cand_cols).reset_index(drop=True)
    n = len(group)
    summary = {"Records": n, "Candidate_months": ";".join(map(str, months))}

    if n < MIN_RECORDS:
        summary["Status"] = f"Insufficient history (<{MIN_RECORDS} annual records with complete rainfall)"
        return summary, [], None

    y_all = group["Yield"].to_numpy(float)
    summary.update(First_year=int(group["Year"].min()), Last_year=int(group["Year"].max()),
                   Mean_yield=float(np.mean(y_all)), Data_flags=data_flags(y_all))

    if not select_features(group, months):
        summary["Status"] = "No significant rainfall month in full history"
        return summary, [], None

    cv = expanding_splits(n, min_train=max(8, n // 2), test_size=2)
    if not cv:
        summary["Status"] = "Insufficient expanding-window folds"
        return summary, [], None

    rows = []
    for fold_no, (tr, te) in enumerate(cv, 1):
        train, test = group.iloc[tr], group.iloc[te]
        ytr, yte = train["Yield"].to_numpy(float), test["Yield"].to_numpy(float)
        ytr_years, yte_years = train["Year"].to_numpy(float), test["Year"].to_numpy(float)
        trend = fit_trend(ytr_years, ytr)
        p_trend = predict_trend(trend, yte_years)
        preds = {"Trend": p_trend, "Mean": np.full(len(te), ytr.mean())}
        feats = select_features(train, months)
        if feats:
            resid = ytr - predict_trend(trend, ytr_years)
            Xtr, Xte = train[feats].to_numpy(float), test[feats].to_numpy(float)
            for name in ("OLS", "RF"):
                mdl = make_model(name)
                mdl.fit(Xtr, resid)
                preds[name] = p_trend + mdl.predict(Xte)
        else:
            preds["OLS"], preds["RF"] = p_trend, p_trend  # fall back to trend
        for k in range(len(te)):
            rows.append({
                "Fold": fold_no, "Year": int(test["Year"].iloc[k]), "Actual": float(yte[k]),
                "Features": ";".join(feats),
                "Pred_Trend": float(preds["Trend"][k]), "Pred_Mean": float(preds["Mean"][k]),
                "Pred_OLS": float(preds["OLS"][k]), "Pred_RF": float(preds["RF"][k]),
            })

    pts = pd.DataFrame(rows)
    mae = {k: float(np.mean(np.abs(pts["Actual"] - pts[f"Pred_{k}"])))
           for k in ("Trend", "Mean", "OLS", "RF")}
    best = "OLS" if mae["OLS"] <= mae["RF"] else "RF"
    skill = 1 - mae[best] / mae["Trend"] if mae["Trend"] > 0 else np.nan
    skill_mean = 1 - mae[best] / mae["Mean"] if mae["Mean"] > 0 else np.nan
    has = pts["Features"] != ""
    coverage = float(has.mean())
    if has.any():
        eb = np.abs(pts.loc[has, "Actual"] - pts.loc[has, f"Pred_{best}"])
        et = np.abs(pts.loc[has, "Actual"] - pts.loc[has, "Pred_Trend"])
        win = float((eb < et).mean())
    else:
        win = np.nan

    summary.update(
        Selected_model=best, MAE_Model=mae[best], MAE_Trend=mae["Trend"], MAE_Mean=mae["Mean"],
        MAE_OLS=mae["OLS"], MAE_RF=mae["RF"], Skill_vs_Trend=skill, Skill_vs_Mean=skill_mean,
        Win_rate_vs_Trend=win, Feature_coverage=coverage,
        Rel_MAE_pct=mae[best] / summary["Mean_yield"] * 100 if summary["Mean_yield"] > 0 else np.nan,
        Test_points=len(pts),
    )
    summary["Data_flags"] = data_flags(y_all, mae["Trend"])

    skillful = (
        np.isfinite(skill) and skill >= min_skill
        and np.isfinite(win) and win >= min_win_rate
        and coverage >= 0.5
    )
    if not skillful:
        summary["Status"] = "Not skillful vs trend baseline"
        return summary, rows, None

    # Final fit on full history (trend + rainfall model on residuals).
    feats = select_features(group, months)
    yrs = group["Year"].to_numpy(float)
    trend = fit_trend(yrs, y_all)
    resid = y_all - predict_trend(trend, yrs)
    mdl = make_model(best)
    mdl.fit(group[feats].to_numpy(float), resid)
    summary["Status"] = "Skillful"
    summary["Selected_features"] = ";".join(feats)
    payload = {
        "model": mdl, "features": feats, "selected_model": best, "trend": trend,
        "skill_vs_trend": skill, "cv_mae": mae[best],
        "note": "yield = trend_intercept + slope*(year - x0) + model.predict(rainfall_features)",
    }
    return summary, rows, payload


def process_group(keys, group, months, min_skill, min_win_rate):
    summary, rows, payload = evaluate_series(group, months, min_skill, min_win_rate)
    return keys, summary, rows, payload


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="District-wise APY CSV")
    ap.add_argument("--grd-dir", required=True, help="Directory containing annual IMD .grd files")
    ap.add_argument("--boundary", required=True, help="Original district-level NWIC GeoJSON")
    ap.add_argument("--state-col", default=None)
    ap.add_argument("--district-col", default=None)
    ap.add_argument("--out", default="research_pipeline_output_v3")
    ap.add_argument("--alignment", choices=["auto", "agri", "calendar"], default="auto",
                    help="agri: Jan-May rainfall belongs to the NEXT calendar year's agri season")
    ap.add_argument("--crop-months-csv", default=None, help="CSV with columns Crop, Months (e.g. 6;7;8)")
    ap.add_argument("--no-crop-window", action="store_true", help="Use all 12 months for every crop")
    ap.add_argument("--keep-seasons", action="store_true", help="Do not collapse duplicate seasons")
    ap.add_argument("--min-skill", type=float, default=0.10, help="Min 1 - MAE_model/MAE_trend")
    ap.add_argument("--min-win-rate", type=float, default=0.60)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading district boundaries...")
    districts = load_districts(args.boundary, args.state_col, args.district_col)
    if len(districts) < 20:
        raise ValueError(f"Only {len(districts)} district polygon(s); this looks like a state outline.")
    masks = make_district_masks(districts)
    print(f"Maharashtra districts: {len(districts)}; with grid cells: {len(masks)}")

    grd_files = find_grd_files(args.grd_dir)
    print(f"GRD years: {min(grd_files)}-{max(grd_files)} ({len(grd_files)} files)")
    rainfall, normals = extract_monthly_rainfall(grd_files, masks)
    rainfall.to_csv(out / "district_monthly_rainfall_departures.csv", index=False)
    normals.to_csv(out / "district_monthly_rainfall_normals.csv", index=False)

    print("\nLoading crop yield records...")
    yields = load_yield_data(args.csv, collapse_seasons=not args.keep_seasons)
    print("Selected crops present:", sorted(yields["Crop"].unique()))
    print("District-crop-season-year records:", len(yields))

    poly_keys, csv_keys = set(districts["_district_norm"]), set(yields["District_key"])
    only_csv, only_poly = sorted(csv_keys - poly_keys), sorted(poly_keys - csv_keys)
    print("District names in CSV but not polygons:", only_csv)
    print("District names in polygons but not CSV:", only_poly)
    pd.DataFrame({"In_CSV_not_polygons": pd.Series(only_csv),
                  "In_polygons_not_CSV": pd.Series(only_poly)}).to_csv(
        out / "district_name_mismatches.csv", index=False)

    agri = yields.attrs.get("agri_year", False) if args.alignment == "auto" else args.alignment == "agri"
    print(f"Year alignment: {'agricultural (Jan-May from Y+1)' if agri else 'calendar'}")

    merged = make_wide_dataset(yields, rainfall, agri)
    merged.to_csv(out / "crop_yield_monthly_rainfall_dataset.csv", index=False)
    print(f"Rows joined to rainfall: {len(merged)} of {len(yields)}")
    if merged.empty:
        raise ValueError("No yield rows joined to rainfall. Check district names and year coverage.")

    crop_months = load_crop_months(args.crop_months_csv, use_window=not args.no_crop_window)

    print("\nCorrelations (detrended, in-window months only, BH-FDR)...")
    corr = correlation_table(merged, crop_months)
    corr.to_csv(out / "monthly_correlation_significance.csv", index=False)
    if not corr.empty:
        print("FDR-significant at 95%:", int(corr["Significant_95"].sum()),
              "| at 99%:", int(corr["Significant_99"].sum()))

    print("\nExpanding-window validation against trend baseline...")
    groups = list(merged.groupby(["Crop", "District", "Season"]))
    print(f"{len(groups)} crop-district-season series")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(process_group)(
            k, g, crop_months.get(k[0], list(range(1, 13))), args.min_skill, args.min_win_rate
        ) for k, g in groups
    )

    summaries, point_rows, trained = [], [], {}
    for keys, summary, rows, payload in results:
        summary.update({"Crop": keys[0], "District": keys[1], "Season": keys[2]})
        summaries.append(summary)
        for r in rows:
            r.update({"Crop": keys[0], "District": keys[1], "Season": keys[2]})
            point_rows.append(r)
        if payload is not None:
            payload.update({"crop": keys[0], "district": keys[1], "season": keys[2]})
            trained[f"{keys[0]}|{keys[1]}|{keys[2]}"] = payload

    first = ["Crop", "District", "Season", "Status"]
    summ = pd.DataFrame(summaries)
    summ = summ[first + [c for c in summ.columns if c not in first]]
    summ.to_csv(out / "model_summary.csv", index=False)
    summ[summ["Status"] == "Skillful"].sort_values("Skill_vs_Trend", ascending=False).to_csv(
        out / "skillful_series.csv", index=False)
    pd.DataFrame(point_rows).to_csv(out / "expanding_cv_predictions.csv", index=False)
    joblib.dump(trained, out / "trained_models_skillful.joblib")

    print("\nStatus counts:")
    print(summ["Status"].value_counts().to_string())
    sk = summ[summ["Status"] == "Skillful"]
    if len(sk):
        print("\nSkillful series per crop:")
        print(sk.groupby("Crop").size().to_string())
        print(f"\nMedian skill vs trend (skillful only): {sk['Skill_vs_Trend'].median():.2f}")
    flagged = summ[summ.get("Data_flags", pd.Series(dtype=str)).fillna("") != ""]
    print(f"Series with data-quality flags: {len(flagged)}")

    print("\nFinished. Outputs in:", out.resolve())
    print(" - model_summary.csv / skillful_series.csv / expanding_cv_predictions.csv")
    print(" - monthly_correlation_significance.csv / district_name_mismatches.csv")
    print(" - trained_models_skillful.joblib (only skillful series)")
    print("\nCrop month windows are generic assumptions: verify before interpreting results.")


if __name__ == "__main__":
    main()
