# Global Earthquakes & Tsunami Risk Analysis (1990–2023)
**Introduction to Big Data — Project Report**

**Team / Group #:** ______________________  
**Project Title / Idea:** Global Earthquakes & Tsunami Risk Analysis (1990–2023)  
**Dataset Source:** [All the Earthquakes Dataset: from 1990–2023 (Kaggle / USGS)](https://www.kaggle.com/datasets/alessandrolobello/the-ultimate-earthquake-dataset-from-1990-2023)

| # | Student Name | Student ID |
|---|---|---|
| 1 | Youssef Tamer Hammam | 692400669 |
| 2 | Moustafa Ahmed Mohamed Helmy | 692400630 |
| 3 | Tahseen M. Shawwa | 692400792 |
| 4 | Mohamed Mahmoud Esmaiel | 692400588 |
| 5 | | |
| 6 | | |
| 7 | | |

## 1. Problem Statement
Earthquakes and earthquake-induced tsunamis cause severe human and economic losses worldwide. Processing more than three decades of global seismic catalogs requires scalable Big Data tooling to clean millions of records, identify geographic hotspots, and predict rare tsunami events. Our project addresses two core objectives:
1. **Country Seismic Ranking:** Determine which countries experience the highest volume of earthquakes overall and the highest volume of strong earthquakes (`magnitude >= 4.5`).
2. **Tsunami Risk Prediction:** Build and evaluate Machine Learning classifiers in **PySpark MLlib** to predict whether an earthquake will trigger a tsunami (`tsunami = 1` vs `0`).

## 2. Dataset & Attribution
- **File:** `Eartquakes-1990-2023.csv` (~494.8 MB)
- **Source:** [Kaggle — All the Earthquakes Dataset (1990–2023)](https://www.kaggle.com/datasets/alessandrolobello/the-ultimate-earthquake-dataset-from-1990-2023) (USGS Earthquake Catalog)
- **Scale & Schema:** `3,445,751` raw records across `12` columns (`time`, `place`, `status`, `tsunami`, `significance`, `data_type`, `magnitudo`, `state`, `longitude`, `latitude`, `depth`, `date`), spanning **1990–2023**.

## 3. Methodology & Data Preprocessing
All data cleaning and feature engineering were executed in **Apache Spark (PySpark)** inside [project.ipynb](project.ipynb):
1. **Inspection:** Checked nulls (`0` missing values), duplicates (`16,869` exact duplicate rows), numeric ranges (`magnitudo` min `-9.99`), and category distributions (`status`, `data_type`, `tsunami`).
2. **Deduplication & Cleaning:** Removed `16,869` duplicates via `.dropDuplicates()`, renamed typo column `magnitudo` → `magnitude`, trimmed whitespace in `state` and `place`, and lowercased `status` (`reviewed` / `REVIEWED`) and `data_type`.
3. **Filtering:** Retained only actual earthquakes (`data_type == "earthquake"`) with valid timestamps and realistic magnitudes (`magnitude.between(-2.0, 10.0)`), removing sentinel `-9.99` rows and non-earthquake events (quarry blasts, explosions, ice quakes). Final cleaned dataset: **`3,344,713` earthquakes**.
4. **Temporal & Country Engineering:** Parsed `date` into `timestamp` (`year`, `month`), and mapped US states/territories in `state` (e.g., `California`, `Alaska`, `Nevada`, `Hawaii`, `Puerto Rico`) to `"United States"` for accurate country-level comparison.

## 4. Apache Spark Usage
- **DataFrames & Caching:** Distributed ingestion of 3.44M rows and in-memory `.cache()` for iterative queries and ML training.
- **Spark SQL & Window Functions:** Registered `earthquakes` temp view and used `GROUP BY` + `DENSE_RANK() OVER (ORDER BY COUNT(*) DESC)` to rank the top 15 countries overall and at `magnitude >= 4.5`.
- **Spark Joins:** Joined categorized earthquake counts against a seismological `severity_ref` lookup table (`Micro` through `Great`).
- **Spark MLlib:** Built `Pipeline` workflows (`VectorAssembler` → `StandardScaler` → Classifier) trained on balanced data.

## 5. Exploratory Data Analysis & Results
- **Country Activity:** The United States leads in *total* recorded earthquakes (driven by dense US sensor networks detecting micro-quakes `< 2.0`), whereas Ring of Fire nations (**Indonesia**, **Japan**, **Papua New Guinea**, **Chile**, **Philippines**) dominate strong earthquakes (`magnitude >= 4.5`) and tsunamis.
- **Tsunami Drivers:** Correlation heatmaps, boxplots, and Magnitude vs. Depth scatter plots show that tsunami earthquakes (`1,528` total) cluster at **high magnitude** and **shallow depth**, along oceanic subduction zones.

## 6. Machine Learning Evaluation

### 6.1 Notebook baseline (Spark MLlib)
We split `df_clean` into an **80% training set** (`2,675,349` rows) and **20% untouched test set** (`669,364` rows, `317` tsunamis). Features: `magnitude`, `depth`, `latitude`, `longitude`, and `month` (`significance` was excluded to prevent target leakage). To address the ~0.044% class imbalance, we balanced **only the training split** at a 5:1 ratio (`6,016` non-tsunamis : `1,217` tsunamis).

| Model | AUC-ROC | AUC-PR | Accuracy | F1 | Tsunamis Caught (TP / 317) | False Alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9958 | 0.1938 | 0.9887 | 0.9939 | 305 (96.2%) | 7,537 |
| Decision Tree | 0.9946 | 0.0914 | 0.9865 | 0.9928 | **314 (99.1%)** | 9,024 |
| Logistic Regression | 0.9915 | 0.0866 | 0.9831 | 0.9910 | 283 (89.3%) | 11,301 |

In this baseline, Random Forest has the highest AUC-ROC, AUC-PR, accuracy, and F1, and the fewest false alarms (`7,537`).

### 6.2 Production model (`train_tsunami_model.py` → `tsunami_model.py`)
The live dashboard uses an upgraded 16-feature scikit-learn pipeline targeting USGS tsunami information statements (`tsunami == 1`). Data auditing revealed that USGS ComCat only activated the `tsunami` flag starting **February 6, 2013** — all `1,896,315` rows in `1990–2012` carry `tsunami = 0` (including the 2004 Sumatra M9.1 and 2011 Tohoku M9.1 mega-quakes). Restricting production training to the labeled era (`ts >= 2013-02-01`: `1,428,498` rows, `1,778` positives) eliminates pre-2013 false-negative corruption.

Training negatives are hard-sampled by magnitude band with inverse-sampling-rate weights so isotonic-calibrated probabilities match true catalog base rates. **16 engineered features** capture core seismology (`magnitude`, `depth`, `log_depth`, `is_shallow`, `mag_depth_ratio`), coastline & ocean proximity via a `0.20°` `global-land-mask` `BallTree` (`is_offshore`, `dist_ocean_km`, `signed_coast_km`), physical seafloor displacement proxies (`coastal_mag_eff`, `seafloor_energy_proxy`), antimeridian-safe 3D spherical coordinates (`sin_lat`, `cos_lat_sin_lon`, `cos_lat_cos_lon`), and leakage-free multi-scale tsunami-corridor density (`dist_tsunami_zone_km`, `dist_tsunami_5nn_km`, `tsunami_neighbors_300km`).

- Split: stratified 80/20 on `2013+` labeled era. Sampled training rows: `32,707`; untouched test rows: `285,700` (`356` positives).

| Model | AUC-ROC | AUC-PR | Brier | Brier skill vs base rate |
|---|---:|---:|---:|---:|
| **CalibratedEnsemble (55% ET + 45% RF, winner)** | **0.9976** | **0.7160** | **0.00057** | **0.540** |
| ExtraTrees | 0.9963 | 0.7119 | 0.00056 | 0.554 |
| RandomForest | 0.9958 | 0.6260 | 0.00067 | 0.458 |
| HistGradientBoosting | 0.9972 | 0.5921 | 0.00072 | 0.419 |

Winner selection uses highest **AUC-PR** (ties broken by lowest Brier). On an independent **future temporal robustness split** (train `2013–2021`, test `2022–2026`, `246,265` events), `CalibratedEnsemble` achieves `AUC-ROC 0.9981`, `AUC-PR 0.6901`, `Brier 0.00091`, and `Brier Skill 0.529` — outperforming every single base classifier.

**Sanity checks on known events:** **6 of 6 PASS** — 2011 Tohoku (`87.2%`), 2004 Sumatra (`54.7%`), 2023 Turkey-Syria (`24.1%`), Elfin Cove Alaska M4.2 (`48.1%`), Houston Alaska M3.7 (`7.8%`), and California M2.5 (`0.0%`).

**Hybrid Physics Safeguard (`tsunami_model.py`):** As an independent physical guardrail alongside the calibrated ML score, the dashboard pairs automatic **Offshore vs. Inland** detection (`global-land-mask`) with a **NOAA/PTWC Physics-Based Hazard Check** (`CRITICAL` for shallow offshore `Mw >= 7.5, depth < 70 km`; `WATCH` for `Mw >= 6.5, depth < 70 km`; plus a smooth `0–100%` physical hazard index).

Note: the notebook baseline and the production model use different features, splits, and sampling, so their metrics are not directly comparable.

## 7. Interactive Dashboard
Built with **Streamlit + Plotly** (`app.py`) reading compact Parquet files from `data_processed/` (no Spark or `.joblib` pickles required at runtime, enabling seamless Streamlit Community Cloud deployment):
- **Sidebar Controls:** Year range (`1990–2026`), country multiselect, strong-earthquakes-only (`Mw >= 4.5`) toggle, tsunami-only map toggle, live USGS feed window (`Last Hour`, `Last 24 Hours`, `Last 7 Days`), NASA GIBS satellite basemap switcher (`BlueMarble Bathymetry`, `BlueMarble True-Color`, and `VIIRS Black Marble Earth at Night`), and CSV export.
- **KPIs & Transparency:** Total Earthquakes, Tsunami Events, Max Magnitude, Top Country, and a collapsible *Data & Methodology* panel documenting target semantics and model calibration.
- **5 Interactive Tabs:**
  1. **Live USGS & NASA Satellite:** Pulls real-time USGS GeoJSON earthquake feeds, scores each event with the calibrated production model, displays the latest update timestamp and automated risk alerts, and renders events over live NASA GIBS imagery.
  2. **Top Countries & Preparedness:** Ranks the highest-activity countries, visualizes annual seismic trends, and pairs rankings with coastal disaster preparedness recommendations.
  3. **3D Globe & Time-Lapse:** Interactive `orthographic` 3D globe with time-lapse playback including all `363` Egypt earthquakes, all `1,799` historical tsunamis, and sampled global strong events through 2026.
  4. **What-If Tsunami Simulator:** Lets users test historical presets or custom `Magnitude`, `Depth`, `Latitude`, and `Longitude` values with automatic Offshore/Inland detection (`global-land-mask`), side-by-side **Catalog ML Probability (%)** and **NOAA/PTWC Physics Hazard Index (%)** gauges, and a NASA satellite pinpoint map.
  5. **PySpark MLlib Arena:** Interactive model comparison table, AUC-PR and zoomed metric comparisons, row-normalized confusion matrix, and feature importance breakdown.

## 8. Coastal Population Risk & Disaster Preparedness Recommendations
Moving beyond binary tsunami prediction (`0` vs `1`), spatial analysis of strong shallow earthquakes (`magnitude >= 4.5`) highlights where seismic hazards intersect with densely populated coastlines:
- **Highest-Risk Coastal Zones:** Pacific "Ring of Fire" subduction corridors — **Indonesia**, **Japan**, **Philippines**, **Chile**, **Papua New Guinea**, and **Alaska / U.S. West Coast** — where high-magnitude shallow offshore earthquakes frequently generate tsunamis.
- **Regional Preparedness Priorities (e.g., Mediterranean / Egypt):** While countries such as **Egypt** experience far fewer tsunamis than the Pacific Rim, historical shallow events near the **Gulf of Aqaba** and **Eastern Mediterranean** still warrant targeted coastal early-warning readiness.
- **Actionable Recommendations:**
  1. **Prioritize Early-Warning Sirens & Evacuation Routes** in densely populated coastal cities adjacent to shallow subduction trenches (Indonesia, Japan, Chile, Philippines).
  2. **Enforce Seismic-Resilient Building Codes** for coastal infrastructure and ports in high-frequency `magnitude >= 4.5` zones.
  3. **Deploy Automated Triage Thresholds:** Trigger immediate coastal watches when offshore earthquakes exceed `magnitude >= 6.5` at shallow depths (`< 70 km`), combining our calibrated 16-feature `CalibratedEnsemble` (`AUC-PR 0.716`, 6/6 historical sanity checks passing) with the basin-agnostic NOAA/PTWC physics check for operational reliability.

## 9. Future Work (Space-to-Coast Roadmap)
With live USGS GeoJSON streaming, NASA GIBS satellite imagery, and the hybrid What-If Tsunami Simulator already operational in `app.py`, the next phase expands the platform into a complete space-to-coast early-warning system:
1. **NOAA DART Deep-Ocean Satellite Buoys:** Stream real-time ocean-bottom pressure telemetry from DART buoys to verify physical wave generation immediately after offshore earthquakes.
2. **Coastal Population Exposure Layer:** Overlay gridded coastal population density datasets onto seismic and tsunami hazard zones to quantify human exposure and prioritize evacuation corridors.
3. **IoT Space-to-Coast Early-Warning Hardware Prototype:** Connect dashboard alerts to a physical coastal warning unit built with an **ESP32**, **MPU-6050** 3-axis seismic accelerometer, **Ublox NEO-6M GPS**, **SX1278 LoRa** (with a **Swarm M138 / Iridium** satellite backhaul option for off-grid coastlines), LCD status panel, siren buzzer, and an **SG90 micro-servo** floodgate actuator.

## 10. Conclusion
PySpark enabled fast, reproducible cleaning, SQL ranking, and MLlib modeling across 3.44M+ seismic records, while the calibrated production model, NOAA/PTWC physics safeguard, and 5-tab Streamlit + Plotly Command Center turned those findings into a live decision-support platform with a clear roadmap toward satellite buoys and IoT coastal warning hardware.
