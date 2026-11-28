
import calendar
import time
from pathlib import Path

import requests

# IMD 0.25° daily gridded rainfall archive
URL = "https://imdpune.gov.in/cmpg/Griddata/rainfall.php"

START_YEAR = 1995
END_YEAR = 2024

OUTPUT_DIR = Path("historicRainfallDataBase")

# IMD grid dimensions
NLON = 135
NLAT = 129
BYTES_PER_VALUE = 4  # float32

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

session = requests.Session()
session.headers.update({
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://imdpune.gov.in/",
    "Origin": "https://imdpune.gov.in",
})

def expected_file_size(year):
    days = 366 if calendar.isleap(year) else 365
    return days * NLON * NLAT * BYTES_PER_VALUE


def download_year(year):
    filename = OUTPUT_DIR / f"imd_rainfall_daily_{year}.grd"
    expected_size = expected_file_size(year)

    # Skip already downloaded and validated files
    if filename.exists() and filename.stat().st_size == expected_size:
        print(f"[SKIP] {year}: already downloaded")
        return True

    print(f"[DOWNLOAD] {year}...", end=" ", flush=True)

    try:
        response = session.post(
            URL,
            data={"rain": str(year)},
            timeout=180
        )
        response.raise_for_status()

        data = response.content

        if len(data) != expected_size:
            print("FAILED")
            print(f"  Expected: {expected_size:,} bytes")
            print(f"  Received: {len(data):,} bytes")
            print("  Server may have returned an error or unexpected data.")
            return False

        # Write to temporary file first
        temp_file = filename.with_suffix(".grd.part")
        temp_file.write_bytes(data)
        temp_file.replace(filename)

        print(f"OK ({len(data) / (1024 * 1024):.2f} MB)")
        return True

    except requests.RequestException as error:
        print(f"FAILED: {error}")
        return False


def main():
    successful = []
    failed = []

    print(f"IMD Rainfall Downloader: {START_YEAR}-{END_YEAR}")
    print(f"Output: {OUTPUT_DIR.resolve()}")
    print("-" * 55)

    for year in range(START_YEAR, END_YEAR + 1):
        if download_year(year):
            successful.append(year)
        else:
            failed.append(year)

        time.sleep(0.5)

    print("\n" + "=" * 55)
    print(f"Completed: {len(successful)}/{END_YEAR - START_YEAR + 1}")
    print(f"Failed: {len(failed)}")

    if failed:
        print("Failed years:", failed)

    print(f"Data directory: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
