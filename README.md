# Global Earthquakes & Tsunami Risk Analysis (1990–2023)

An end-to-end Big Data project analyzing **3.44M+ global seismic records** using **Apache Spark (PySpark)**, **Spark SQL**, **Spark MLlib**, and an interactive **Streamlit + Plotly** dashboard. The dashboard's tsunami-risk model is a scikit-learn model that is trained and served from `tsunami_model.py`.

## Project Goals
1. **Top Earthquake Countries:** Identify and rank which countries experience the most earthquakes overall and the most strong earthquakes (`magnitude >= 4.5`) using Spark SQL and `DENSE_RANK()`.
2. **Tsunami Prediction:** Compare classifiers to predict whether an earthquake triggers a tsunami bulletin. The notebook uses Spark MLlib (Random Forest, Decision Tree, Logistic Regression); the production model is a 16-feature isotonic-calibrated **ExtraTrees + RandomForest ensemble** (`CalibratedEnsemble`) trained on the USGS labeled era (`2013-02-01` onward).
3. **Interactive Dashboard:** Present KPIs, live USGS earthquakes over NASA GIBS satellite imagery, country rankings & coastal preparedness, a 3D globe & time-lapse, a hybrid What-If tsunami simulator (Catalog ML + automatic Offshore/Inland detection + NOAA/PTWC physics hazard check), and PySpark MLlib results in Streamlit.

## Dataset
- **Name:** All the Earthquakes Dataset: from 1990–2023 (`Eartquakes-1990-2023.csv`, ~495 MB)
- **Source:** [Kaggle — All the Earthquakes Dataset (1990–2023)](https://www.kaggle.com/datasets/alessandrolobello/the-ultimate-earthquake-dataset-from-1990-2023) (compiled from the USGS Earthquake Catalog)
- **Scale:** `3,445,751` raw records → `3,344,713` cleaned earthquake records after deduplication (`16,869` duplicates removed), string normalization, filtering non-earthquake events, and removing sentinel magnitudes (`-9.99`).
- *Note: `Eartquakes-1990-2023.csv` is excluded from GitHub (`.gitignore`) due to the 100 MB file limit. Pre-computed files in `data_processed/` let the dashboard run without the CSV.*

## Tech Stack
- **Big Data & ML (notebook):** Apache Spark (`PySpark`), Spark SQL, Spark MLlib (`VectorAssembler`, `StandardScaler`, `RandomForestClassifier`, `DecisionTreeClassifier`, `LogisticRegression`)
- **Production model & Physics Safeguard:** scikit-learn (`ExtraTreesClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, isotonic `CalibratedClassifierCV`, `CalibratedEnsemble`), `BallTree` coastline & multi-scale haversine density features, `global-land-mask` (Offshore/Inland & ocean distance), and NOAA/PTWC physics-based tsunami hazard tiers/scores
- **Analysis & Visualization:** Python, Pandas, Plotly, Matplotlib, Seaborn, NASA GIBS satellite tiles, USGS Live GeoJSON API
- **Dashboard:** Streamlit

## Project Structure
```text
├── project.ipynb                 # Complete PySpark ETL, Spark SQL, joins, EDA, MLlib, calibration & hybrid risk
├── app.py                        # 5-tab Streamlit Command Center (live USGS, NASA GIBS, 3D globe, simulator, MLlib)
├── tsunami_model.py              # Single source of truth: features, calibrated models, land-mask & NOAA/PTWC physics
├── train_tsunami_model.py        # Offline training: hard-negative sampling, model comparison, model card
├── REPORT.md                     # Project report (Markdown source)
├── REPORT.pdf                    # Project report (PDF)
├── presentation.pptx             # Project Day presentation (15 slides, 300-DPI visuals & speaker notes)
├── requirements.txt              # Streamlit Cloud dependencies
├── data_processed/               # Compact precomputed artifacts used by the dashboard
│   ├── country_year.parquet
│   ├── map_events.parquet
│   ├── model_results.parquet
│   ├── feature_importance.parquet
│   ├── sim_train_bal.parquet     # Hard-negative balanced training sample for the production model
│   └── model_card.json           # Winner, metrics, sanity checks, data counts
├── .streamlit/config.toml
├── .gitignore
└── README.md
```
*(Note: `Eartquakes-1990-2023.csv` and optional `data_processed/post_2023_events.csv` are excluded via `.gitignore`.)*

## Model Results

### Production model (`data_processed/model_card.json`)
Target: USGS tsunami information statement issued (`tsunami == 1`). Because USGS ComCat activated the `tsunami` bulletin flag in **February 2013** (`0` positives exist across all `1.89M` rows in `1990–2012`), training is restricted to the labeled era (`2013-02-01` onward: `1,428,498` earthquakes, `1,778` positives). Stratified 80/20 split; hard-negative sampling on training negatives only, with inverse-sampling-rate weights.

- Training rows after sampling: `32,707`
- Test rows: `285,700` (`356` tsunami positives)
- **16 Engineered Features:**
  - *Core seismic:* `magnitude`, `depth`, `log_depth`, `is_shallow`, `mag_depth_ratio`
  - *Coastline & ocean proximity (`global-land-mask` 0.20° `BallTree`):* `is_offshore`, `dist_ocean_km`, `signed_coast_km`
  - *Physical seafloor displacement proxies:* `coastal_mag_eff`, `seafloor_energy_proxy`
  - *Antimeridian-safe 3D spherical coords:* `sin_lat`, `cos_lat_sin_lon`, `cos_lat_cos_lon`
  - *Multi-scale tsunami-corridor context (train positives only):* `dist_tsunami_zone_km`, `dist_tsunami_5nn_km`, `tsunami_neighbors_300km`

| Model | AUC-ROC | AUC-PR | Brier | Brier skill vs base rate |
|---|---:|---:|---:|---:|
| **CalibratedEnsemble (55% ET + 45% RF, winner)** | **0.9976** | **0.7160** | **0.00057** | **0.540** |
| ExtraTrees | 0.9963 | 0.7119 | 0.00056 | 0.554 |
| RandomForest | 0.9958 | 0.6260 | 0.00067 | 0.458 |
| HistGradientBoosting | 0.9972 | 0.5921 | 0.00072 | 0.419 |

The winner is chosen by highest **AUC-PR** (primary metric for extreme 0.12% rare-event imbalance, ties broken by lowest Brier). On an additional strict **future temporal check** (train `2013–2021`, test `2022–2026`, `246,265` events), `CalibratedEnsemble` wins every metric (`AUC-ROC 0.9981`, `AUC-PR 0.6901`, `Brier 0.00091`, `Brier Skill 0.529`).

**Sanity checks on known events: 6 of 6 PASS**
- 2011 Tohoku, Japan (`M9.1`): `87.2%` (expected 50–100%) — **PASS**
- 2004 Sumatra (`M9.1`): `54.7%` (expected 50–100%) — **PASS**
- 2023 Turkey-Syria (`M7.8`, inland): `24.1%` (expected 0–50%) — **PASS**
- Elfin Cove, Alaska (`M4.2`): `48.1%` (expected 0–90%) — **PASS**
- Houston, Alaska (`M3.7`): `7.8%` (expected 0–10%) — **PASS**
- California (`M2.5`): `0.0%` (expected 0–1%) — **PASS**

Treat the ML probabilities as a catalog-based bulletin likelihood, not a forecast of a damaging tsunami. In Tab 4 (*What-If Simulator*), `app.py` pairs this score side-by-side with automatic **Offshore/Inland** classification (`global-land-mask`) and a **NOAA/PTWC physics-based tsunami hazard check** (`0–100%` index & tier) as an independent physical guardrail.

### Earlier notebook results (Spark MLlib, 20% hold-out of `669,364` events, `317` tsunamis)
These come from the first notebook pass and are kept for reference; they are not the production model.

| Model | AUC-ROC | AUC-PR | Accuracy | F1 | Tsunamis Caught (TP / 317) | False Alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.9958 | 0.1938 | 0.9887 | 0.9939 | 305 (96.2%) | 7,537 |
| Decision Tree | 0.9946 | 0.0914 | 0.9865 | 0.9928 | 314 (99.1%) | 9,024 |
| Logistic Regression | 0.9915 | 0.0866 | 0.9831 | 0.9910 | 283 (89.3%) | 11,301 |

## Setup & How to Run

### 1. Install Dependencies
*(Requires Python 3.10+)*
```bash
pip install -r requirements.txt
```

For the notebook only, also install `pyspark` (requires Java 8/11/17), `jupyter`, `matplotlib`, and `seaborn`:
```bash
pip install pyspark jupyter matplotlib seaborn
```

### 2. Run the Interactive Dashboard
```bash
streamlit run app.py
```

### 3. Retrain the Tsunami Model (Optional)
Place `Eartquakes-1990-2023.csv` in the project root, then:
```bash
python train_tsunami_model.py                    # stratified 80/20 split (2013+ labeled era)
python train_tsunami_model.py --split temporal   # train 2013-2021, test 2022-2026
```
This rewrites `data_processed/sim_train_bal.parquet` and `data_processed/model_card.json`.

### 4. Re-run the Notebook (Optional)
Place `Eartquakes-1990-2023.csv` in the project root, then:
```bash
jupyter notebook project.ipynb
```

## Team Members
- Youssef Tamer Hammam — `692400669`
- Moustafa Ahmed Mohamed Helmy — `692400630`
- Tahseen M. Shawwa — `692400792`
- Mohamed Mahmoud Esmaiel — `692400588`
