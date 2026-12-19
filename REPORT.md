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
All data cleaning and feature engineering were executed in **Apache Spark (PySpark)** inside [project.ipynb](file:///x:/FUCK%20OFF/Level%203%20Semester%201/Indtroduction%20to%20Big%20Data/project/project.ipynb):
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
We split `df_clean` into an **80% training set** (`2,675,349` rows) and **20% untouched test set** (`669,364` rows, `317` tsunamis). Features: `magnitude`, `depth`, `latitude`, `longitude`, and `month` (`significance` was excluded to prevent target leakage). To address the ~0.044% class imbalance, we balanced **only the training split** at a 5:1 ratio (`6,016` non-tsunamis : `1,217` tsunamis).

| Model | AUC-ROC | AUC-PR | Accuracy | F1 | Tsunamis Caught (TP / 317) | False Alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9958** | **0.1938** | **0.9887** | **0.9939** | 305 (96.2%) | **7,537** |
| Decision Tree | 0.9946 | 0.0914 | 0.9865 | 0.9928 | **314 (99.1%)** | 9,024 |
| Logistic Regression | 0.9915 | 0.0866 | 0.9831 | 0.9910 | 283 (89.3%) | 11,301 |

**Best Model:** **Random Forest** — achieves the highest `AUC-ROC` (`0.9958`), `Accuracy` (`0.9887`), `F1` (`0.9939`), and **more than 2× higher `AUC-PR` (`0.1938`)** with the fewest false alarms (`7,537`).

## 7. Interactive Dashboard
Built with **Streamlit + Plotly** (`app.py`) reading compact Parquet files from `data_processed/`:
- **Sidebar Filters:** Year range, country multiselect, strong-earthquakes-only (`>= 4.5`) toggle, and tsunami-only map toggle.
- **KPIs:** Earthquakes, Tsunami Events, Max Magnitude, and Top Country.
- **3 Interactive Tabs:** Top Countries & Annual Trends, Global Earthquake/Tsunami Map (`scatter_geo`), and Tsunami ML Model Comparison & Feature Importance.

## 8. Coastal Population Risk & Disaster Preparedness Recommendations
Moving beyond binary tsunami prediction (`0` vs `1`), spatial analysis of strong shallow earthquakes (`magnitude >= 4.5`) highlights where seismic hazards intersect with densely populated coastlines:
- **Highest-Risk Coastal Zones:** Pacific "Ring of Fire" subduction corridors — **Indonesia**, **Japan**, **Philippines**, **Chile**, **Papua New Guinea**, and **Alaska / U.S. West Coast** — where high-magnitude shallow offshore earthquakes frequently generate tsunamis.
- **Regional Preparedness Priorities (e.g., Mediterranean / Egypt):** While countries such as **Egypt** experience far fewer tsunamis than the Pacific Rim, historical shallow events near the **Gulf of Aqaba** and **Eastern Mediterranean** still warrant targeted coastal early-warning readiness.
- **Actionable Recommendations:**
  1. **Prioritize Early-Warning Sirens & Evacuation Routes** in densely populated coastal cities adjacent to shallow subduction trenches (Indonesia, Japan, Chile, Philippines).
  2. **Enforce Seismic-Resilient Building Codes** for coastal infrastructure and ports in high-frequency `magnitude >= 4.5` zones.
  3. **Deploy Automated Triage Thresholds:** Trigger immediate coastal watches when offshore earthquakes exceed `magnitude >= 6.5` at shallow depths (`< 70 km`), where our Random Forest model captures **96.2%** of historical tsunamis.

## 9. Future Work (Project Day Roadmap)
To transition the platform from historical analysis (1990–2023) into a real-time decision-support system for **Project Day**:
1. **Real-Time USGS Earthquake API Integration:** Connect the dashboard to the live **USGS GeoJSON Feed** (`all_day.geojson` / `all_hour.geojson`) to display:
   - **Latest Detected Earthquakes** (location, magnitude, depth, and **Last Data Update** timestamp).
   - **Estimated Tsunami Risk (%)** scored live by our Random Forest model and automated **Risk Alerts**.
2. **Interactive "What-If" Earthquake Risk Simulator:** Allow users to adjust **Earthquake Magnitude**, **Depth (km)**, and **Epicenter Location (Inland vs. Offshore)** to visualize potential tsunami consequences and risk severity in real time.
3. **Coastal Population Exposure Layer:** Overlay global coastal population density datasets onto seismic hazard zones to quantify human exposure and rank cities needing urgent disaster preparedness.

## 10. Conclusion
PySpark enabled fast, reproducible cleaning, SQL ranking, and MLlib modeling across 3.44M+ seismic records, while Streamlit and Plotly turned those findings into a responsive interactive dashboard with clear coastal preparedness recommendations and a roadmap for real-time monitoring.
