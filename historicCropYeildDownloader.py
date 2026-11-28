
import re
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_URL = "https://data.desagri.gov.in"
REPORT_PAGE = f"{BASE_URL}/website/apy-query-report-web"
REPORT_API = f"{BASE_URL}/report/crop/apy-query-report-show"

STATE_ID = "27"       # Maharashtra
DISTRICT_ID = "496"   # Solapur

OUTPUT_DIR = Path("historicCropYieldDataBase")
DEBUG_DIR = OUTPUT_DIR / "debug"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "solapur_all_crops_all_seasons.csv"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64; rv:158.0) "
        "Gecko/20100101 Firefox/158.0"
    ),
    "Accept": "*/*",
    "X-Requested-With": "XMLHttpRequest",
    "Origin": BASE_URL,
    "Referer": REPORT_PAGE,
}


# --------------------------------------------------
# SESSION
# --------------------------------------------------

session = requests.Session()
session.verify = False
session.headers.update(HEADERS)


# --------------------------------------------------
# HTML HELPERS
# --------------------------------------------------

def get_page_configuration():
    """Fetch the report page and extract token, crops,
    seasons and available years."""

    response = session.get(REPORT_PAGE, timeout=60)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    token_input = soup.select_one("#hdnrltoken")

    if not token_input or not token_input.get("value"):
        raise RuntimeError("Could not find CSRF token in report page.")

    token = token_input["value"]

    def read_options(selector):
        result = {}

        for option in soup.select(f"{selector} option"):
            value = option.get("value", "").strip()
            name = option.get_text(" ", strip=True)

            if value and name:
                result[value] = name

        return result

    crops = read_options("#fltrcrops")
    seasons = read_options("#fltrseason")

    year_options = read_options("#fltrstartyear")

    years = sorted(
        int(year)
        for year in year_options
        if year.isdigit()
    )

    if not crops:
        raise RuntimeError("No crop options found.")

    if not seasons:
        raise RuntimeError("No season options found.")

    if not years:
        raise RuntimeError("No year options found.")

    return token, crops, seasons, years


# --------------------------------------------------
# REPORT REQUEST
# --------------------------------------------------

def fetch_report(token, crop_id, season_id, start_year, end_year):
    """Fetch one crop-season report."""

    payload = [
        ("fltrstates[]", STATE_ID),
        ("fltrdistricts[]", DISTRICT_ID),
        ("fltrcrops[]", crop_id),
        ("fltrseason[]", season_id),
        ("fltrstartyear", str(start_year)),
        ("fltrendyear", str(end_year)),
        ("fltrrptformat", "scrview"),
        ("fltrcontribut", "all"),
        ("_token", token),
    ]

    for attempt in range(3):
        try:
            response = session.post(
                REPORT_API,
                data=payload,
                timeout=90,
            )
            response.raise_for_status()

            return response.text

        except requests.RequestException as error:
            if attempt == 2:
                raise

            wait = 2 ** (attempt + 1)
            print(f"  Request failed: {error}. Retrying in {wait}s...")
            time.sleep(wait)


# --------------------------------------------------
# TABLE PARSER
# --------------------------------------------------

YEAR_PATTERN = re.compile(r"(\d{4})\s*[-–]\s*(\d{4})")


def get_header_parts(column):
    """Convert normal or MultiIndex column headers to text."""

    if isinstance(column, tuple):
        parts = [
            str(part).strip()
            for part in column
            if str(part).strip()
            and not str(part).startswith("Unnamed:")
        ]
    else:
        parts = [str(column).strip()]

    return parts


def identify_metric(header):
    text = header.lower()

    if "area" in text:
        return "Area_ha"

    if "production" in text:
        return "Production_tonnes"

    if "yield" in text:
        return "Yield_tonnes_per_ha"

    return None


def identify_static_field(header):
    text = header.lower()

    if "s.no" in text or "s. no" in text or "serial" in text:
        return "Serial_No"

    if "state" in text:
        return "State"

    if "district" in text:
        return "District"

    if "crop" in text:
        return "Crop"

    if "season" in text:
        return "Season"

    return None


def clean_number(value):
    """Convert formatted numeric values to numbers."""

    if pd.isna(value):
        return None

    value = str(value).strip()
    value = value.replace(",", "")

    if value in ("", "-", "--", "NA", "N/A"):
        return None

    try:
        return float(value)
    except ValueError:
        return value


def parse_report(html, crop_id, crop_name, season_id, season_name):
    """Parse the APY HTML table into long-format records."""

    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", id="apyreport")

    if table is None:
        return None

    try:
        frames = pd.read_html(StringIO(str(table)))
    except ValueError:
        return None

    if not frames:
        return None

    df = frames[0]

    year_columns = {}
    static_columns = {}

    # Map HTML headers to years and metrics.
    for column in df.columns:
        parts = get_header_parts(column)
        header = " ".join(parts)

        year_match = YEAR_PATTERN.search(header)
        metric = identify_metric(header)

        if year_match and metric:
            year_label = (
                f"{year_match.group(1)}-{year_match.group(2)}"
            )

            year_columns.setdefault(year_label, {})
            year_columns[year_label][metric] = column

        else:
            for part in parts:
                field = identify_static_field(part)

                if field:
                    static_columns[field] = column
                    break

    if not year_columns:
        return None

    records = []

    for _, row in df.iterrows():

        # Ignore completely empty rows.
        if row.isna().all():
            continue

        static_data = {}

        for field, column in static_columns.items():
            value = row[column]

            if pd.notna(value):
                static_data[field] = str(value).strip()

        for year_label, metrics in year_columns.items():

            record = {
                **static_data,
                "Crop_ID": crop_id,
                "Crop": crop_name,
                "Season_Code": season_id,
                "Season": season_name,
                "Agricultural_Year": year_label,
                "Area_ha": None,
                "Production_tonnes": None,
                "Yield_tonnes_per_ha": None,
            }

            for metric_name, column in metrics.items():
                record[metric_name] = clean_number(row[column])

            # Skip completely empty year entries.
            if any(
                record[key] is not None
                for key in (
                    "Area_ha",
                    "Production_tonnes",
                    "Yield_tonnes_per_ha",
                )
            ):
                records.append(record)

    return records


# --------------------------------------------------
# MAIN DOWNLOADER
# --------------------------------------------------

def main():

    print("Fetching DES report configuration...")

    token, crops, seasons, years = get_page_configuration()

    start_year = min(years)
    end_year = max(years)

    print(f"\nDistrict: Solapur")
    print(f"Crop count: {len(crops)}")
    print(f"Season count: {len(seasons)}")
    print(f"Available years: {start_year}-{end_year}")

    print("\nCrops discovered:")

    for crop_id, crop_name in crops.items():
        print(f"  {crop_id}: {crop_name}")

    print("\nSeasons discovered:")

    for season_id, season_name in seasons.items():
        print(f"  {season_id}: {season_name}")

    total_jobs = len(crops) * len(seasons)
    completed = 0

    all_records = []

    for crop_id, crop_name in crops.items():

        for season_id, season_name in seasons.items():

            completed += 1

            print(
                f"\n[{completed}/{total_jobs}] "
                f"{crop_name} | {season_name}"
            )

            try:
                html = fetch_report(
                    token=token,
                    crop_id=crop_id,
                    season_id=season_id,
                    start_year=start_year,
                    end_year=end_year,
                )

                records = parse_report(
                    html=html,
                    crop_id=crop_id,
                    crop_name=crop_name,
                    season_id=season_id,
                    season_name=season_name,
                )

                if records is None:
                    debug_name = (
                        f"crop_{crop_id}_season_{season_id}.html"
                    )

                    (DEBUG_DIR / debug_name).write_text(
                        html,
                        encoding="utf-8",
                    )

                    print("  No parseable table. Saved HTML for inspection.")

                elif not records:
                    print("  No reported data.")

                else:
                    all_records.extend(records)
                    print(f"  Retrieved {len(records)} records.")

            except Exception as error:
                print(f"  ERROR: {error}")

            # Avoid sending requests too quickly.
            time.sleep(0.8)

    # --------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------

    if not all_records:
        print("\nNo records retrieved. Check the debug HTML files.")
        return

    df = pd.DataFrame(all_records)

    columns = [
        "State",
        "District",
        "Crop_ID",
        "Crop",
        "Season_Code",
        "Season",
        "Agricultural_Year",
        "Area_ha",
        "Production_tonnes",
        "Yield_tonnes_per_ha",
    ]

    # Keep the output schema consistent.
    for column in columns:
        if column not in df.columns:
            df[column] = None

    df = df[columns]

    df = df.drop_duplicates()

    df = df.sort_values(
        by=["Crop", "Season", "Agricultural_Year"],
        na_position="last",
    )

    df.to_csv(OUTPUT_CSV, index=False)

    print("\n-----------------------------------")
    print("DOWNLOAD COMPLETE")
    print("-----------------------------------")
    print(f"Records: {len(df):,}")
    print(f"Unique crops: {df['Crop'].nunique()}")
    print(f"Unique seasons: {df['Season'].nunique()}")
    print(f"Output: {OUTPUT_CSV.resolve()}")
    print("-----------------------------------")


if __name__ == "__main__":
    main()
