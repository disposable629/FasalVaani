
import argparse
import json
import re
import warnings
from pathlib import Path

import geopandas as gpd
import shapely


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path("boundaries/district_nwic_wgs84.geojson")
OUTPUT_FILE = Path("district_nwic_wgs84_optimized.geojson")

# Approximately 100 metres at Maharashtra's latitude.
# Increase to 0.002 or 0.005 for smaller files.
SIMPLIFY_TOLERANCE = 0.001

REQUIRED_DISTRICTS = {
    "ahmednagar": "Ahmednagar",
    "ahilyanagar": "Ahmednagar",

    "beed": "Beed",
    "bid": "Beed",

    "osmanabad": "Osmanabad",
    "dharashiv": "Osmanabad",

    "sangli": "Sangli",
}

# Common district-name properties in administrative GeoJSON files.
NAME_COLUMNS = [
    "District",
    "district",
    "DISTRICT",
    "dtname",
    "DTNAME",
    "DIST_NAME",
    "district_name",
    "NAME_2",
    "name",
]


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_name(name):
    name = str(name).strip().lower()

    name = re.sub(r"\s+district$", "", name)
    name = re.sub(r"[^a-z0-9]", "", name)

    return name


def find_name_column(gdf):

    for column in NAME_COLUMNS:
        if column in gdf.columns:
            return column

    raise ValueError(
        "Could not identify district-name column.\n"
        f"Available columns: {list(gdf.columns)}"
    )


# --------------------------------------------------
# LOAD GEOJSON
# --------------------------------------------------

def load_source():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input GeoJSON not found: {INPUT_FILE}"
        )

    print(f"Loading: {INPUT_FILE}")

    gdf = gpd.read_file(INPUT_FILE)

    if gdf.empty:
        raise ValueError("Input GeoJSON contains no features.")

    if gdf.crs is None:
        warnings.warn(
            "Source CRS is missing. Assuming EPSG:4326 "
            "because the input is named district_nwic_wgs84."
        )
        gdf = gdf.set_crs("EPSG:4326")

    # Ensure WGS84.
    gdf = gdf.to_crs("EPSG:4326")

    print(f"Source features: {len(gdf)}")
    print(f"Source CRS: {gdf.crs}")

    return gdf


# --------------------------------------------------
# FILTER REQUIRED DISTRICTS
# --------------------------------------------------

def filter_districts(gdf):

    name_column = find_name_column(gdf)

    print(f"District property: {name_column}")

    gdf = gdf.copy()

    gdf["_normalized"] = (
        gdf[name_column]
        .astype(str)
        .map(normalize_name)
    )

    gdf["_district"] = (
        gdf["_normalized"]
        .map(REQUIRED_DISTRICTS)
    )

    selected = gdf[
        gdf["_district"].notna()
    ].copy()

    if selected.empty:
        raise ValueError(
            "None of the required districts were found.\n"
            f"Available names: "
            f"{sorted(gdf[name_column].dropna().unique())}"
        )

    found = set(selected["_district"])

    expected = set(REQUIRED_DISTRICTS.values())

    missing = expected - found

    if missing:
        raise ValueError(
            f"Missing required districts: {sorted(missing)}"
        )

    print("\nMatched districts:")

    for district in sorted(found):
        count = (
            selected["_district"] == district
        ).sum()

        print(f"  {district}: {count} source feature(s)")

    return selected


# --------------------------------------------------
# FIX AND DISSOLVE GEOMETRIES
# --------------------------------------------------

def dissolve_districts(gdf):

    # Repair invalid geometries.
    gdf["geometry"] = gdf.geometry.map(
        lambda geom: (
            shapely.make_valid(geom)
            if geom is not None and not geom.is_empty
            else None
        )
    )

    gdf = gdf[
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
    ].copy()

    # Merge duplicate features and alternate district names.
    dissolved = gdf.dissolve(
        by="_district",
        as_index=False,
    )

    # Keep only the fields required by the dashboard.
    dissolved["District"] = dissolved["_district"]

    dissolved["district_key"] = (
        dissolved["_district"]
        .map({
            "Ahmednagar": "ahmednagar",
            "Beed": "beed",
            "Osmanabad": "osmanabad",
            "Sangli": "sangli",
        })
    )

    dissolved = dissolved[
        ["District", "district_key", "geometry"]
    ]

    return dissolved


# --------------------------------------------------
# SIMPLIFY GEOMETRIES
# --------------------------------------------------

def simplify_districts(gdf):

    print(
        f"\nSimplifying geometries "
        f"(tolerance={SIMPLIFY_TOLERANCE} degrees)..."
    )

    gdf = gdf.copy()

    gdf["geometry"] = gdf.geometry.simplify(
        SIMPLIFY_TOLERANCE,
        preserve_topology=True,
    )

    # Final validity check.
    gdf["geometry"] = gdf.geometry.map(
        shapely.make_valid
    )

    return gdf


# --------------------------------------------------
# EXPORT OPTIMIZED GEOJSON
# --------------------------------------------------

def export_geojson(gdf):

    # Remove unnecessary GeoJSON metadata and round coordinates.
    geojson = json.loads(
        gdf.to_json(
            drop_id=True,
            to_wgs84=True,
        )
    )

    def round_coordinates(obj):

        if isinstance(obj, list):

            if (
                len(obj) >= 2
                and isinstance(obj[0], (int, float))
                and isinstance(obj[1], (int, float))
            ):
                return [
                    round(float(value), 5)
                    for value in obj
                ]

            return [
                round_coordinates(item)
                for item in obj
            ]

        return obj

    for feature in geojson["features"]:

        feature["geometry"]["coordinates"] = (
            round_coordinates(
                feature["geometry"]["coordinates"]
            )
        )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            geojson,
            file,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    print("\nExport successful!")
    print(f"Output: {OUTPUT_FILE.resolve()}")
    print(f"Districts: {len(geojson['features'])}")

    original_size = INPUT_FILE.stat().st_size
    optimized_size = OUTPUT_FILE.stat().st_size

    print(f"\nOriginal size: {original_size / 1024:.2f} KB")
    print(f"Optimized size: {optimized_size / 1024:.2f} KB")

    if original_size:
        reduction = (
            1 - optimized_size / original_size
        ) * 100

        print(f"Size reduction: {reduction:.2f}%")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    gdf = load_source()

    selected = filter_districts(gdf)

    districts = dissolve_districts(selected)

    districts = simplify_districts(districts)

    export_geojson(districts)


if __name__ == "__main__":
    main()
