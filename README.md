# Global Earthquakes & Tsunami Risk Analysis (1990–2023)

An end-to-end Big Data project analyzing **3.44M+ global seismic records** using **Apache Spark (PySpark)**, **Spark SQL**, **Spark MLlib**, and an interactive **Streamlit + Plotly** dashboard.

## Project Goals
1. **Top Earthquake Countries:** Identify and rank which countries experience the most earthquakes overall and the most strong earthquakes (`magnitude >= 4.5`) using Spark SQL and `DENSE_RANK()`.
2. **Tsunami Prediction:** Train and compare **Random Forest**, **Decision Tree**, and **Logistic Regression** models in PySpark MLlib to predict whether an earthquake triggers a tsunami.
3. **Interactive Dashboard:** Present KPIs, country rankings, a global earthquake/tsunami map, and ML model results in Streamlit.

## Dataset
- **Name:** All the Earthquakes Dataset: from 1990–2023 (`Eartquakes-1990-2023.csv`, ~495 MB)
- **Source:** [Kaggle — All the Earthquakes Dataset (1990–2023)](https://www.kaggle.com/datasets/alessandrolobello/the-ultimate-earthquake-dataset-from-1990-2023) (compiled from the USGS Earthquake Catalog)
- **Scale:** `3,445,751` raw records → `3,344,713` cleaned earthquake records after deduplication (`16,869` duplicates removed), string normalization, filtering non-earthquake events, and removing sentinel magnitudes (`-9.99`).
- *Note: `Eartquakes-1990-2023.csv` is excluded from GitHub due to the 100 MB file limit. Pre-aggregated Parquet files are included in `data_processed/` so the dashboard runs immediately after cloning.*

## Tech Stack
- **Big Data & ML:** Apache Spark (`PySpark`), Spark SQL, Spark MLlib (`VectorAssembler`, `StandardScaler`, `RandomForestClassifier`, `DecisionTreeClassifier`, `LogisticRegression`)
- **Analysis & Visualization:** Python, Pandas, Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit

## Project Structure
```text
├── project.ipynb              # PySpark ETL, Spark SQL, Joins, EDA, and MLlib modeling
├── app.py                     # Interactive Streamlit dashboard
├── REPORT.md                  # Concise project report
├── data_processed/            # Exported Parquet summaries for the dashboard
│   ├── country_year.parquet
│   ├── map_events.parquet
│   ├── model_results.parquet
│   └── feature_importance.parquet
├── .gitignore
└── README.md
```

## Model Results (20% Hold-Out Test Split — `669,364` Earthquakes)
| Model | AUC-ROC | AUC-PR | Accuracy | F1 | Tsunamis Caught (TP / 317) | False Alarms (FP) |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest (Best)** | **0.9958** | **0.1938** | **0.9887** | **0.9939** | 305 (96.2%) | **7,537** |
| Decision Tree | 0.9946 | 0.0914 | 0.9865 | 0.9928 | **314 (99.1%)** | 9,024 |
| Logistic Regression | 0.9915 | 0.0866 | 0.9831 | 0.9910 | 283 (89.3%) | 11,301 |

## Setup & How to Run

### 1. Install Dependencies
*(Requires Python 3.10+ and Java 8/11/17 for PySpark)*
```bash
pip install pyspark pandas numpy matplotlib seaborn plotly streamlit pyarrow
```

### 2. Run the Interactive Dashboard
```bash
streamlit run app.py
```

### 3. Re-run the Notebook (Optional)
Download `Eartquakes-1990-2023.csv` into the project root and run:
```bash
jupyter notebook project.ipynb
```

## Team Members
- Youssef Tamer Hammam — `692400669`
- Moustafa Ahmed Mohamed Helmy — `692400630`
- Tahseen M. Shawwa — `692400792`
- Mohamed Mahmoud Esmaiel — `692400588`
