import pandas as pd
import plotly.express as px
import streamlit as st

@st.cache_data
def load_data():
    country_year = pd.read_parquet("data_processed/country_year.parquet")
    map_events = pd.read_parquet("data_processed/map_events.parquet")
    model_results = pd.read_parquet("data_processed/model_results.parquet")
    feature_imp = pd.read_parquet("data_processed/feature_importance.parquet")
    return country_year, map_events, model_results, feature_imp


st.set_page_config(page_title="Earthquake & Tsunami Dashboard", page_icon="🌍", layout="wide")

country_year, map_events, model_results, feature_imp = load_data()

# --- Title & Description ---
st.title("🌍 Global Earthquakes & Tsunami Risk Dashboard (1990–2023)")
st.markdown("Built with **PySpark**, **Spark SQL**, and **Spark MLlib** across **3.34M+ cleaned earthquakes**.")

# --- Sidebar Filters ---
st.sidebar.header("🔎 Filters")
min_yr, max_yr = int(country_year["year"].min()), int(country_year["year"].max())
year_range = st.sidebar.slider("Year Range", min_yr, max_yr, (min_yr, max_yr))

all_countries = sorted(country_year["country"].unique().tolist())
selected_countries = st.sidebar.multiselect("Filter Countries (leave empty for all)", all_countries)

strong_only = st.sidebar.checkbox("Strong Earthquakes Only (Magnitude >= 4.5)", value=False)
tsunami_only = st.sidebar.checkbox("Tsunami Events Only (Map)", value=False)

# Apply filters
cy_f = country_year[country_year["year"].between(year_range[0], year_range[1])]
if selected_countries:
    cy_f = cy_f[cy_f["country"].isin(selected_countries)]

count_col = "strong_earthquakes" if strong_only else "total_earthquakes"

# --- KPIs ---
total_eq = int(cy_f[count_col].sum())
total_tsu = int(cy_f["tsunami_count"].sum())
max_mag = float(cy_f["max_mag"].max()) if len(cy_f) > 0 else 0.0
top_country_df = cy_f.groupby("country", as_index=False)[count_col].sum().sort_values(count_col, ascending=False)
top_country = top_country_df.iloc[0]["country"] if len(top_country_df) > 0 else "N/A"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Earthquakes", f"{total_eq:,}")
c2.metric("Tsunami Events", f"{total_tsu:,}")
c3.metric("Max Magnitude", f"{max_mag:.1f}")
c4.metric("Top Country", top_country)

# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["🏆 Top Countries & Trends", "🗺️ Global Map", "🤖 Tsunami ML Models"])

with tab1:
    top_n = st.slider("Top N Countries", 5, 25, 15)
    col1, col2 = st.columns(2)

    with col1:
        all_df = (
            cy_f.groupby("country", as_index=False)["total_earthquakes"]
            .sum()
            .sort_values("total_earthquakes", ascending=False)
            .head(top_n)
            .sort_values("total_earthquakes")
        )
        fig_all = px.bar(
            all_df, x="total_earthquakes", y="country", orientation="h",
            title=f"Top {top_n} Countries (All Earthquakes)",
            labels={"total_earthquakes": "Total Earthquakes", "country": "Country"},
            color="total_earthquakes", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_all, use_container_width=True)

    with col2:
        sig_df = (
            cy_f.groupby("country", as_index=False)["strong_earthquakes"]
            .sum()
            .sort_values("strong_earthquakes", ascending=False)
            .head(top_n)
            .sort_values("strong_earthquakes")
        )
        fig_sig = px.bar(
            sig_df, x="strong_earthquakes", y="country", orientation="h",
            title=f"Top {top_n} Countries (Magnitude >= 4.5)",
            labels={"strong_earthquakes": "Strong Earthquakes", "country": "Country"},
            color="strong_earthquakes", color_continuous_scale="Reds"
        )
        st.plotly_chart(fig_sig, use_container_width=True)

    yr_agg = cy_f.groupby("year", as_index=False)[count_col].sum().sort_values("year")
    fig_y = px.line(
        yr_agg, x="year", y=count_col, markers=True,
        title="Annual Earthquake Trend",
        labels={"year": "Year", count_col: "Earthquakes"}
    )
    st.plotly_chart(fig_y, use_container_width=True)

with tab2:
    mf = map_events[map_events["year"].between(year_range[0], year_range[1])].copy()
    if selected_countries:
        mf = mf[mf["country"].isin(selected_countries)]
    if tsunami_only:
        mf = mf[mf["tsunami"] == 1]

    mf = mf.sort_values("tsunami")
    mf["Tsunami"] = mf["tsunami"].map({0: "No Tsunami", 1: "Tsunami"})

    fig_map = px.scatter_geo(
        mf, lat="latitude", lon="longitude", color="Tsunami",
        color_discrete_map={"No Tsunami": "#4c72b0", "Tsunami": "#d62728"},
        hover_name="place", hover_data={"country": True, "magnitude": True, "depth": True, "year": True},
        opacity=0.65, projection="natural earth",
        title="Global Earthquakes: Tsunami vs. Non-Tsunami"
    )
    fig_map.update_geos(showcountries=True, countrycolor="lightgray", showocean=True, oceancolor="#eaf4fc")
    fig_map.update_layout(height=540, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

with tab3:
    st.subheader("Tsunami Prediction Model Comparison (PySpark MLlib)")
    st.success(f"Best Model: **{model_results.iloc[0]['Model']}** (AUC-PR = {model_results.iloc[0]['AUC-PR']}, AUC-ROC = {model_results.iloc[0]['AUC-ROC']})")
    st.dataframe(model_results, use_container_width=True)

    mc1, mc2 = st.columns(2)
    with mc1:
        fig_pr = px.bar(
            model_results, x="Model", y="AUC-PR", color="Model", text="AUC-PR",
            title="Model Comparison — AUC-PR"
        )
        fig_pr.update_traces(textposition="outside")
        st.plotly_chart(fig_pr, use_container_width=True)

    with mc2:
        fig_fi = px.bar(
            feature_imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
            title="Random Forest Feature Importance", color="Importance", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_fi, use_container_width=True)