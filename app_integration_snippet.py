# ---------------------------------------------------------------------------------------
# Paste into app.py (needs tsunami_model.py next to it, and data_processed/sim_train_bal.parquet
# + data_processed/model_card.json produced by train_tsunami_model.py). No pyspark, no joblib.
# ---------------------------------------------------------------------------------------
import json

import pandas as pd
import streamlit as st

from tsunami_model import fit_production_model, predict_tsunami_probability


@st.cache_resource(show_spinner="Fitting calibrated tsunami-bulletin model (first load only)...")
def load_risk_model():
    card = json.load(open("data_processed/model_card.json"))
    # Refits the winning isotonic-calibrated model from the compact parquet and builds the
    # haversine BallTree from the label==1 rows. Deterministic (fixed seeds), same code as training.
    model, tree = fit_production_model("data_processed/sim_train_bal.parquet", card["winner"])
    return model, tree, card


risk_model, risk_tree, model_card = load_risk_model()


def score(df: pd.DataFrame):
    """Returns P(USGS tsunami bulletin) in [0,1]; NaN where magnitude/depth/lat/lon are missing."""
    return predict_tsunami_probability(risk_model, risk_tree, df)


# ---- Tab 1: Live USGS feed ------------------------------------------------------------
# `live` has: time, place, magnitude, depth, latitude, longitude, and the USGS flag column
# (called `tsunami` in the earlier snippet / `usgs_tsunami_flag` in your version).
live["Model risk (%)"] = (score(live) * 100).round(2)
live = live.rename(columns={"usgs_tsunami_flag": "USGS Bulletin", "tsunami": "USGS Bulletin"})
st.dataframe(
    live[["time", "place", "magnitude", "depth", "Model risk (%)", "USGS Bulletin"]].head(15),
    hide_index=True, use_container_width=True,
    column_config={"Model risk (%)": st.column_config.NumberColumn(format="%.2f%%"),
                   "USGS Bulletin": st.column_config.CheckboxColumn()},
)

# ---- Tab 4: What-if simulator (month input is gone: the model no longer uses it) -------
c1, c2 = st.columns(2)
mag = c1.slider("Magnitude", 2.0, 9.5, 6.5, 0.1)
depth = c1.slider("Depth (km)", 0.0, 700.0, 20.0, 1.0)
lat = c2.number_input("Latitude", -90.0, 90.0, 38.30)
lon = c2.number_input("Longitude", -180.0, 180.0, 142.37)
p = score(pd.DataFrame([{"magnitude": mag, "depth": depth, "latitude": lat, "longitude": lon}]))[0]
st.metric("P(USGS issues a tsunami bulletin)", f"{p:.2%}")
st.caption("Calibrated to USGS catalog base rates (1990-2024). A bulletin is an information statement, "
           "not a destructive-tsunami forecast. Not an official warning.")
