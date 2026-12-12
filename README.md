# Global Earthquakes & Tsunami Risk Analysis (1990–2023)

An end-to-end Big Data project analyzing **3.44M+ global seismic records** using **Apache Spark (PySpark)**, **Spark SQL**, **Spark MLlib**, and an interactive **Streamlit + Plotly** dashboard.

## Project Goals
1. **Top Earthquake Countries:** Identify and rank which countries experience the most earthquakes overall and the most strong earthquakes (`magnitude >= 4.5`) using Spark SQL and `DENSE_RANK()`.
2. **Tsunami Prediction:** Train and compare **Random Forest**, **Decision Tree**, and **Logistic Regression** models in PySpark MLlib to predict whether an earthquake triggers a tsunami.
3. **Interactive Dashboard:** Present KPIs, country rankings, a global earthquake/tsunami map, and ML model results in Streamlit.

## Dataset
- **Name:** Global Earthquakes (1990–2023) (`Eartquakes-1990-2023.csv`, ~495 MB)
- **Source:** USGS Earthquake Catalog via Kaggle *(add your exact Kaggle URL here)*
- **Scale:** `3,445,751` raw records → `3,344,713` cleaned earthquake records after deduplication, string normalization, and filtering invalid magnitudes.
- *Note: `Eartquakes-1990-2023.csv` is excluded from GitHub due to the 100 MB file limit. Pre-aggregated Parquet files are included in `data_processed/` so the dashboard runs immediately after cloning.*

## Tech Stack
- **Big Data & ML:** Apache Spark (`PySpark`), Spark SQL, Spark MLlib (`VectorAssembler`, `StandardScaler`, `RandomForestClassifier`, `DecisionTreeClassifier`, `LogisticRegression`)
- **Analysis & Visualization:** Python, Pandas, Matplotlib, Seaborn, Plotly
- **Dashboard:** Streamlit

## Project Structure
```text
├── project.ipynb              # PySpark ETL, Spark SQL, EDA, and MLlib modeling
├── app.py                     # Interactive Streamlit dashboard
├── data_processed/            # Exported Parquet summaries for the dashboard
│   ├── country_year.parquet
│   ├── map_events.parquet
│   ├── model_results.parquet
│   └── feature_importance.parquet
├── .gitignore
└── README.md
```

## Model Results (20% Hold-Out Test Split)
| Model | AUC-ROC | AUC-PR | Accuracy | F1 |
|---|---:|---:|---:|---:|
| **Random Forest (Best)** | **0.9958** | **0.1938** | **0.9887** | **0.9939** |
| Decision Tree | 0.9946 | 0.0914 | 0.9865 | 0.9928 |
| Logistic Regression | 0.9915 | 0.0866 | 0.9831 | 0.9910 |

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
