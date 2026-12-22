# Global Earthquakes & Tsunami Risk Analysis (1990–2023)

An end-to-end Big Data project analyzing **3.44M+ global seismic records** using **Apache Spark (PySpark)**, **Spark SQL**, **Spark MLlib**, and an interactive **Streamlit + Plotly** dashboard. The dashboard's tsunami-risk model is a scikit-learn model that is trained and served from `tsunami_model.py`.

## Project Goals
1. **Top Earthquake Countries:** Identify and rank which countries experience the most earthquakes overall and the most strong earthquakes (`magnitude >= 4.5`) using Spark SQL and `DENSE_RANK()`.
2. **Tsunami Prediction:** Compare classifiers to predict whether an earthquake triggers a tsunami bulletin. The notebook uses Spark MLlib (Random Forest, Decision Tree, Logistic Regression); the production model is a calibrated HistGradientBoosting / Random Forest model (see below).
3. **Interactive Dashboard:** Present KPIs, country rankings, a global earthquake/tsunami map, live USGS earthquakes, a what-if simulator, and ML model results in Streamlit.

## Dataset
- **Name:** All the Earthquakes Dataset: from 1990–2023 (`Eartquakes-1990-2023.csv`, ~495 MB)
- **Source:** [Kaggle — All the Earthquakes Dataset (1990–2023)](https://www.kaggle.com/datasets/alessandrolobello/the-ultimate-earthquake-dataset-from-1990-2023) (compiled from the USGS Earthquake Catalog)
- **Scale:** `3,445,751` raw records → `3,344,713` cleaned earthquake records after deduplication (`16,869` duplicates removed), string normalization, filtering non-earthquake events, and removing sentinel magnitudes (`-9.99`).
- *Note: `Eartquakes-1990-2023.csv` is excluded from GitHub (`.gitignore`) due to the 100 MB file limit. Pre-computed files in `data_processed/` let the dashboard run without the CSV.*

## Tech Stack
- **Big Data & ML (notebook):** Apache Spark (`PySpark`), Spark SQL, Spark MLlib (`VectorAssembler`, `StandardScaler`, `RandomForestClassifier`, `DecisionTreeClassifier`, `LogisticRegression`)
- **Production model:** scikit-learn (`HistGradientBoostingClassifier`, `RandomForestClassifier`, isotonic `CalibratedClassifierCV`), BallTree haversine distance features
- **Analysis & Visualization:** Python, Pandas, Plotly, Matplotlib, Seaborn
- **Dashboard:** Streamlit

## Project Structure
```text
├── project.ipynb                 # PySpark ETL, Spark SQL, joins, EDA, and MLlib modeling
├── project_v2.ipynb              # Later revision of the notebook
├── app.py                        # Streamlit dashboard (live USGS feed, map, simulator, model tab)
├── tsunami_model.py              # Shared feature engineering + calibrated models (train & serve)
├── train_tsunami_model.py        # Offline training: hard-negative sampling, model comparison, model card
├── app_integration_snippet.py    # Standalone reference snippet for wiring tsunami_model.py into an app
├── REPORT.md                     # Project report (source)
├── REPORT.pdf                    # Project report (PDF)
├── presentation.pptx             # Project presentation
├── requirements.txt              # Dashboard dependencies
├── data_processed/               # Precomputed outputs used by the dashboard
│   ├── country_year.parquet
│   ├── map_events.parquet
│   ├── post_2023_events.csv      # Events after 2023 (live/recent context)
│   ├── model_results.parquet
│   ├── feature_importance.parquet
│   ├── sim_train_bal.parquet     # Balanced training sample for the production model
│   └── model_card.json           # Winner, metrics, sanity checks, data counts
├── .streamlit/config.toml
├── .gitignore
└── README.md
```

## Model Results

### Production model (`data_processed/model_card.json`)
Target: USGS tsunami information statement issued (`tsunami == 1`). Stratified 80/20 split; hard-negative sampling on training data only, with inverse-sampling-rate weights.

- Training rows after sampling: `41,635`
- Test rows: `664,963` (`356` tsunami positives)
- Features: `magnitude`, `depth`, `latitude`, `longitude`, `abs_latitude`, `is_shallow`, `mag_depth_ratio`, `mag_sq`, `dist_tsunami_zone_km`

| Model | AUC-ROC | AUC-PR | Brier | Brier skill vs base rate |
|---|---:|---:|---:|---:|
| **HistGradientBoosting (winner)** | **0.9986** | **0.2390** | **0.00045** | **0.153** |
| RandomForest | 0.9975 | 0.2273 | 0.00046 | 0.148 |

The winner is chosen by lowest Brier score (ties broken by AUC-PR).

**Sanity checks on known events:** 4 of 6 pass. Two fail:
- 2011 Tohoku, Japan: predicted `14.1%` (expected 50–100%)
- 2004 Sumatra: predicted `0.4%` (expected 50–100%)

Treat the probabilities as a catalog-based bulletin likelihood, not a forecast of a damaging tsunami.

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
python train_tsunami_model.py                    # stratified 80/20 split (spec'd)
python train_tsunami_model.py --split temporal   # train <= 2018, test >= 2019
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
