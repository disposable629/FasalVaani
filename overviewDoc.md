# Crop Yield Predictor — Dataset Documentation

**Project location:** Solapur, Maharashtra, India  
**Primary datasets:** DES Agricultural Production Statistics (APY) and IMD Gridded Daily Rainfall  
**Purpose:** Historical analysis of rainfall, agricultural area, crop production, and crop yield.

---

# 1. Project Data Overview

This project uses two primary datasets:

| Dataset | Source | Format | Purpose |
|---|---|---|---|
| Crop statistics | Directorate of Economics and Statistics (DES), Government of India | CSV | Historical crop area, production and yield |
| Daily rainfall | India Meteorological Department (IMD) | GRD binary | Historical daily rainfall measurements |

The datasets have different spatial and temporal resolutions:

- Crop statistics are available at the district level.
- Rainfall data is available on a geographical grid with 0.25° spatial resolution.
- Crop statistics are reported by agricultural year, crop and season.
- Rainfall is recorded daily.

The datasets can eventually be combined to study how rainfall patterns influence crop production and yield in Solapur.

---

# 2. Crop Yield Dataset

## 2.1 File Information

**Filename:** `solapur_all_crops_all_seasons.csv`

**Directory:** `historicCropYieldDataBase/`

**Source:** Directorate of Economics and Statistics, Government of India.

**Report page:**  
https://data.desagri.gov.in/website/apy-query-report-web

**Report API:**  
https://data.desagri.gov.in/report/crop/apy-query-report-show

The CSV contains agricultural statistics for Solapur district, filtered by crop and agricultural season.

## 2.2 CSV Schema

The CSV contains the following ten columns:

| Column | Data type | Description |
|---|---|---|
| `State` | String | Name of the state |
| `District` | String | Name of the district |
| `Crop_ID` | Integer | Unique identifier assigned to a crop in the DES dataset |
| `Crop` | String | Name of the crop |
| `Season_Code` | String | Short identifier representing the agricultural season |
| `Season` | String | Full name of the agricultural season |
| `Agricultural_Year` | String | Agricultural reporting year |
| `Area_ha` | Float | Area cultivated, in hectares |
| `Production_tonnes` | Float | Total crop production, in metric tonnes |
| `Yield_tonnes_per_ha` | Float | Crop yield, in metric tonnes per hectare |

## 2.3 Column Descriptions

### 1. State

- Contains the state name.
- Current dataset value: `Maharashtra`.
- All records belong to Maharashtra.

### 2. District

- Contains the district name.
- Current dataset value: `Solapur`.
- All records belong to Solapur district.

### 3. Crop_ID

- Numeric identifier assigned to each crop by the DES reporting system.
- It can be used to identify crops without relying on text names.
- Different crops have different IDs.

Example from the DES crop selection:

| Crop | Crop_ID |
|---|---:|
| Rice | 1 |
| Jowar | 3 |

These are examples, not a complete crop-ID mapping. The actual unique IDs should be obtained from the downloaded CSV.

### 4. Crop

- Contains the crop's name.
- Examples include Rice and Jowar.
- The dataset can contain multiple crops.

This column is used to filter records for a particular crop.

### 5. Season_Code

Identifies the agricultural season using a short code.

| Code | Season |
|---|---|
| `R` | Rabi |
| `K` | Kharif |
| `A` | Autumn |
| `W` | Winter |
| `S` | Summer |
| `Y` | Whole Year |

The actual CSV may contain only a subset of these seasons.

### 6. Season

Contains the readable name of the agricultural season.

| Season | Description |
|---|---|
| Rabi | Crops generally cultivated during the winter growing season |
| Kharif | Crops generally cultivated during the monsoon season |
| Autumn | Crops classified under the autumn season |
| Winter | Crops classified under the winter season |
| Summer | Crops cultivated during the summer season |
| Whole Year | Crops cultivated throughout the year |

`Season_Code` and `Season` represent the same classification in different formats.

### 7. Agricultural_Year

- Represents the agricultural reporting year.
- Usually stored as a string.
- Examples: `2022-23`, `2021-22`.

This is not necessarily equivalent to a calendar year.

For plotting, the starting year can be extracted. For example:

| Agricultural_Year | Plotting year |
|---|---:|
| 2022-23 | 2022 |
| 2021-22 | 2021 |
| 2020-21 | 2020 |

The complete agricultural-year label should be retained when reporting results.

### 8. Area_ha

- Represents the cultivated area.
- Unit: hectares (ha).
- One hectare equals 10,000 square metres.

This variable helps measure how much land was used for growing a particular crop.

### 9. Production_tonnes

- Represents the total quantity of crop produced.
- Unit: metric tonnes.
- One metric tonne equals 1,000 kilograms.

Production is affected by both cultivated area and crop yield.

### 10. Yield_tonnes_per_ha

- Represents crop production per unit of cultivated area.
- Unit: tonnes per hectare.

Yield is one of the most important variables in this project because it allows crop productivity to be compared across years.

Conceptually:

**Yield = Production / Cultivated Area**

The reported yield is supplied by the source dataset. It should be used as provided, while checking for missing values and unusual records.

---

## 2.4 Unique Values in the CSV

Categorical columns contain a limited number of unique values, while numeric columns can contain many different measurements.

The following columns should be inspected for unique values:

| Column | Expected nature of unique values |
|---|---|
| State | State names |
| District | District names |
| Crop_ID | Crop identifiers |
| Crop | Crop names |
| Season_Code | Season codes |
| Season | Season names |
| Agricultural_Year | Agricultural-year labels |
| Area_ha | Numeric measurements |
| Production_tonnes | Numeric measurements |
| Yield_tonnes_per_ha | Numeric measurements |

### Extract every unique value

Run this command from the project directory:

```python
import pandas as pd

df = pd.read_csv(
    "historicCropYieldDataBase/solapur_all_crops_all_seasons.csv"
)

for column in df.columns:
    print(f"\n{'=' * 50}")
    print(f"COLUMN: {column}")
    print(f"UNIQUE COUNT: {df[column].nunique()}")

    values = sorted(
        df[column].dropna().unique(),
        key=lambda x: str(x)
    )

    for value in values:
        print(value)
```

This prints the complete unique-value list from the actual downloaded dataset.

### Generate a dataset summary

```python
import pandas as pd

df = pd.read_csv(
    "historicCropYeildDataBase/solapur_all_crops_all_seasons.csv"
)

summary = pd.DataFrame({
    "Column": df.columns,
    "Data Type": df.dtypes.astype(str).values,
    "Unique Values": df.nunique().values,
    "Missing Values": df.isna().sum().values,
})

print(summary.to_string(index=False))
```

---

# 3. IMD Historical Rainfall Dataset

## 3.1 Source Information

**Source:** India Meteorological Department (IMD), Pune.

**Dataset:** Daily Gridded Rainfall Data, 0.25° × 0.25°.

**Official page:**  
https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html

**NetCDF alternative:**  
https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html

The binary GRD dataset contains daily rainfall measurements over a geographical grid covering India.

## 3.2 GRD File Format

A `.grd` file in this dataset is a binary data file.

Unlike CSV files, it does not contain readable column names or rows. It stores numerical values directly in binary form.

The expected representation used by the project is:

| Property | Value |
|---|---|
| File extension | `.grd` |
| Data type | 32-bit floating-point |
| Byte order | Little-endian |
| NumPy data type | `<f4` |
| Grid width | 135 points |
| Grid height | 129 points |
| Spatial resolution | 0.25° |
| Measurement | Daily rainfall |
| Unit | Millimetres (mm) |

The grid contains:

\[
135 \times 129 = 17,415
\]

spatial grid points per day.

## 3.3 Geographical Coordinates

The grid coordinates are generated using the following values:

| Parameter | Value |
|---|---:|
| Starting longitude | 66.5° E |
| Starting latitude | 6.5° N |
| Longitude interval | 0.25° |
| Latitude interval | 0.25° |
| Number of longitude points | 135 |
| Number of latitude points | 129 |

Longitude values:

\[
66.5,\ 66.75,\ 67.0,\ldots,\ 100.0
\]

Latitude values:

\[
6.5,\ 6.75,\ 7.0,\ldots,\ 38.5
\]

The grid can be represented as a two-dimensional array:

```python
rainfall_grid.shape == (129, 135)
```

The first array index represents latitude, and the second represents longitude.

## 3.4 Daily Data Organization

Each yearly GRD file contains one daily grid for every calendar day of that year.

| Year type | Number of days |
|---|---:|
| Normal year | 365 |
| Leap year | 366 |

For example, 2024 is a leap year.

Its complete three-dimensional rainfall array has the shape:

```python
(366, 129, 135)
```

The first dimension represents the day of the year.

The second and third dimensions represent the geographical grid.

Conceptually:

```text
Rainfall Dataset
│
├── Day 1
│   └── 129 × 135 rainfall grid
│
├── Day 2
│   └── 129 × 135 rainfall grid
│
├── Day 3
│   └── 129 × 135 rainfall grid
│
└── ...
```

## 3.5 File Size Calculation

Each rainfall value uses 4 bytes because it is a 32-bit floating-point number.

The expected file size is:

\[
\text{File Size}
=
\text{Days}
\times129
\times135
\times4
\]

For 2024:

\[
366\times129\times135\times4
=
25,495,560\text{ bytes}
\]

This is the expected size of a complete 2024 file.

A file-size mismatch may indicate an incomplete download, a different data representation, or an incorrect assumption about the number of daily records.

## 3.6 Missing Values

Some grid cells may contain special missing-data values.

The project treats values below -900 as missing:

```python
rainfall[rainfall < -900] = float("nan")
```

This converts invalid or missing observations into `NaN`.

Missing values should be excluded from averages and statistical calculations.

---

# 4. Recommended GRD File Organization

The historical rainfall files should be stored separately from the crop statistics.

Suggested directory structure:

```text
cropYeildP/
│
├── historicCropYieldDataBase/
│   └── solapur_all_crops_all_seasons.csv
│
├── historicRainfallDataBase/
│   ├── imd_daily_rainfall_1995.grd
│   ├── imd_daily_rainfall_1996.grd
│   ├── imd_daily_rainfall_1997.grd
│   ├── ...
│   └── imd_daily_rainfall_2024.grd
│
├── allCropYieldVisualizations/
│
├── rainfallVisualizations/
│
├── visualizeAllCropCombinations.py
│
└── README.md
```

### Naming convention

Use:

```text
imd_daily_rainfall_YEAR.grd
```

Examples:

```text
imd_daily_rainfall_2000.grd
imd_daily_rainfall_2001.grd
imd_daily_rainfall_2002.grd
imd_daily_rainfall_2024.grd
```

The year in the filename should match the calendar year represented by the daily observations.

---

# 5. How to Read GRD Files Using Python

## 5.1 Required Libraries

Install the required libraries:

```bash
pip install numpy matplotlib pandas
```

## 5.2 Load a GRD File

```python
import numpy as np
from pathlib import Path

YEAR = 2024

FILE = Path(
    f"historicRainfallDataBase/imd_daily_rainfall_{YEAR}.grd"
)

if not FILE.exists():
    raise FileNotFoundError(FILE)

days = 366 if YEAR % 4 == 0 and (
    YEAR % 100 != 0 or YEAR % 400 == 0
) else 365

rainfall = np.fromfile(FILE, dtype="<f4")

expected_values = days * 129 * 135

if rainfall.size != expected_values:
    raise ValueError(
        f"Unexpected number of values: {rainfall.size}; "
        f"expected {expected_values}"
    )

rainfall = rainfall.reshape(days, 129, 135)

# Replace missing values
rainfall[rainfall < -900] = np.nan

print("Rainfall shape:", rainfall.shape)
```

This produces a three-dimensional NumPy array:

```python
(days, latitude_points, longitude_points)
```

Each daily grid can then be accessed using:

```python
day_1 = rainfall[0]
day_2 = rainfall[1]
day_3 = rainfall[2]
```

Python uses zero-based indexing, so `rainfall[0]` represents January 1.

---

# 6. Visualizing Daily Rainfall Maps

The following example visualizes one daily rainfall grid using Matplotlib.

```python
import numpy as np
import matplotlib.pyplot as plt

YEAR = 2024
DAY = 200

rainfall_grid = rainfall[DAY - 1]

longitudes = 66.5 + np.arange(135) * 0.25
latitudes = 6.5 + np.arange(129) * 0.25

plt.figure(figsize=(12, 8))

plt.imshow(
    rainfall_grid,
    extent=[
        longitudes.min(),
        longitudes.max(),
        latitudes.min(),
        latitudes.max()
    ],
    origin="lower",
    aspect="auto",
    cmap="Blues"
)

plt.colorbar(label="Rainfall (mm)")

plt.title(
    f"Daily Rainfall Distribution - {YEAR}, Day {DAY}"
)

plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()
plt.show()
```

This generates a geographical rainfall heatmap.

- Blue shades represent rainfall intensity.
- The colour bar indicates rainfall in millimetres.
- The axes represent longitude and latitude.

For geographically accurate map rendering, the grid can also be plotted with a geographic mapping library and appropriate map projection.

---

# 7. Visualizing Rainfall Over Time

The daily data can be used to generate animations showing how rainfall changes over an entire year.

A typical animation contains:

1. January 1 rainfall map.
2. January 2 rainfall map.
3. January 3 rainfall map.
4. Subsequent daily rainfall maps.
5. December 31 rainfall map.

This can be exported as an MP4 video using Matplotlib animation and FFmpeg.

Install FFmpeg on Garuda Linux:

```bash
sudo pacman -S ffmpeg
```

The project's rainfall visualization scripts can use:

- NumPy to load the binary data.
- Matplotlib to render daily maps.
- Matplotlib animation to generate a time sequence.
- FFmpeg to export the animation as an MP4 file.

---

# 8. Connecting Rainfall and Crop Yield Data

The two datasets can eventually be combined to investigate the relationship between rainfall and agricultural productivity.

The intended analysis focuses on:

- Solapur district.
- Individual crops.
- Individual agricultural seasons.
- Historical agricultural years.

For example, the project initially focuses on Rabi Jowar.

## 8.1 Important Rainfall Periods

Rainfall should not be treated as one undifferentiated annual quantity.

For Rabi crops, the preceding monsoon rainfall can be particularly important.

Useful periods to investigate include:

| Period | Months | Purpose |
|---|---|---|
| Southwest monsoon | June–September | Measures monsoon rainfall |
| Post-monsoon | October–December | Measures rainfall around the early Rabi growing period |
| Annual | January–December | Measures total calendar-year rainfall |

The relevant rainfall period should be selected according to the crop's growing cycle.

## 8.2 Possible Analysis Variables

| Variable | Description |
|---|---|
| Annual rainfall | Total rainfall during a calendar year |
| Monsoon rainfall | Total rainfall from June to September |
| Post-monsoon rainfall | Total rainfall from October to December |
| Normal rainfall | Long-term reference rainfall for a selected period |
| Actual rainfall | Observed rainfall for the year |
| Rainfall deficit | Percentage shortfall from normal rainfall |
| Crop area | Cultivated area in hectares |
| Crop production | Total production in tonnes |
| Crop yield | Production per hectare |

## 8.3 Rainfall Deficit

A rainfall deficit can be calculated as:

\[
D =
\frac{R_{\text{normal}}-R_{\text{actual}}}
{R_{\text{normal}}}\times100
\]

Where:

- \(R_{\text{normal}}\) is the reference rainfall.
- \(R_{\text{actual}}\) is the observed rainfall.
- \(D\) is the percentage rainfall deficit.

A positive result indicates a rainfall deficit, while a negative result indicates rainfall above the reference value.

## 8.4 Potential Visualizations

The combined datasets can support:

1. Annual rainfall vs crop yield.
2. Monsoon rainfall vs Rabi crop yield.
3. Rainfall deficit vs crop yield.
4. Historical crop production trends.
5. Cultivated area vs production.
6. Rainfall distribution maps.
7. Year-wise rainfall anomaly maps.

---

# 9. Data Handling Considerations

1. Preserve the original downloaded CSV and GRD files.
2. Do not modify the original rainfall binary files.
3. Validate GRD file sizes before loading.
4. Handle leap years correctly.
5. Convert missing rainfall values to `NaN`.
6. Keep rainfall measurements in millimetres.
7. Keep crop area in hectares.
8. Keep crop production in tonnes.
9. Keep crop yield in tonnes per hectare.
10. Distinguish calendar years from agricultural years.
11. Match rainfall to the appropriate crop growing period.
12. Avoid interpreting correlation as proof of causation.

**Important:** The GRD files contain rainfall for the entire geographical grid, not just Solapur. Solapur-specific rainfall must be extracted from the relevant grid cells or a defined district boundary.

---

# 10. Reference Sources

1. Directorate of Economics and Statistics — Agricultural Production Statistics (APY):  
   https://data.desagri.gov.in/website/apy-query-report-web

2. India Meteorological Department — 0.25° Daily Gridded Rainfall Binary Data:  
   https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html

3. India Meteorological Department — NetCDF Rainfall Data:  
   https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_NetCDF.html

---

**End of Documentation**

*This document describes the current CSV schema and the GRD binary representation used by the project. The exact unique crop IDs, crop names, agricultural years and seasons should be generated from the downloaded CSV rather than assumed from the source website's full catalogue.*
