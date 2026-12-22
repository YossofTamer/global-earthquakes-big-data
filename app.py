import json
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
import streamlit as st

st.set_page_config(
    page_title="Global Seismic & Tsunami Command Center (1990–2026)",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Dark Command-Center CSS ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-title {
        font-size: 2.25rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00D4FF 0%, #38BDF8 45%, #F43F5E 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #94A3B8;
        font-size: 1.0rem;
        margin-bottom: 1.1rem;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111827, #1E293B);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 14px 18px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

USGS_FEEDS = {
    "🔴 Last Hour": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson",
    "🟠 Last 24 Hours": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson",
    "🟡 Last 7 Days": "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.geojson",
}


@st.cache_data
def load_data():
    country_year = pd.read_parquet("data_processed/country_year.parquet")
    map_events = pd.read_parquet("data_processed/map_events.parquet")
    model_results = pd.read_parquet("data_processed/model_results.parquet")
    feature_imp = pd.read_parquet("data_processed/feature_importance.parquet")
    return country_year, map_events, model_results, feature_imp


@st.cache_resource
def load_simulator_model():
    train_bal = pd.read_parquet("data_processed/sim_train_bal.parquet")
    features = ["magnitude", "depth", "latitude", "longitude", "month"]
    target_col = "label" if "label" in train_bal.columns else "tsunami"
    clf = RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42, n_jobs=-1)
    clf.fit(train_bal[features], train_bal[target_col])
    return clf


@st.cache_data(ttl=60)
def fetch_usgs_feed(url: str):
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    last_updated = pd.to_datetime(data["metadata"]["generated"], unit="ms", utc=True)
    rows = []
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [None, None, None])
        mag = props.get("mag")
        if mag is None or coords[0] is None or coords[1] is None:
            continue
        t_utc = pd.to_datetime(props.get("time"), unit="ms", utc=True)
        rows.append(
            {
                "time_utc": t_utc,
                "month": int(t_utc.month),
                "place": props.get("place") or "Unknown",
                "magnitude": float(mag),
                "longitude": float(coords[0]),
                "latitude": float(coords[1]),
                "depth": float(coords[2]) if coords[2] is not None else 10.0,
                "usgs_tsunami_flag": int(props.get("tsunami") or 0),
            }
        )
    return pd.DataFrame(rows), last_updated


def get_nasa_layers():
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    return {
        "🛰️ NASA True-Color Satellite (VIIRS)": (
            f"https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            f"VIIRS_SNPP_CorrectedReflectance_TrueColor/default/{yesterday}/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.jpg"
        ),
        "🌊 NASA Ocean Bathymetry & Trenches": (
            "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            "BlueMarble_ShadedRelief_Bathymetry/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpg"
        ),
    }


country_year, map_events, model_results, feature_imp = load_data()
sim_model = load_simulator_model()

# --- Header ---
st.markdown(
    '<div class="hero-title">🌍 Global Seismic & Tsunami Command Center (1990–2026)</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="hero-sub">Powered by <b>Apache Spark (PySpark)</b>, <b>Spark MLlib</b>, '
    f'<b>Live USGS Feeds</b> & <b>NASA GIBS Satellite Imagery</b> across '
    f'<b>{int(country_year["total_earthquakes"].sum()):,} cleaned earthquakes</b>.</div>',
    unsafe_allow_html=True,
)

# --- Sidebar Filters ---
st.sidebar.header("🎛️ Historical Filters")
min_yr, max_yr = int(country_year["year"].min()), int(country_year["year"].max())
year_range = st.sidebar.slider("Year Range", min_yr, max_yr, (min_yr, max_yr))

all_countries = sorted(country_year["country"].unique().tolist())
selected_countries = st.sidebar.multiselect("Filter Countries (empty = All)", all_countries)

strong_only = st.sidebar.checkbox("Strong Earthquakes Only (Mag ≥ 4.5)", value=False)
tsunami_only = st.sidebar.checkbox("Tsunami Events Only (Map)", value=False)

st.sidebar.markdown("---")
st.sidebar.caption("💡 Try **Live USGS + NASA Satellite** or **What-If Simulator**!")

# Apply historical filters
cy_f = country_year[country_year["year"].between(year_range[0], year_range[1])]
if selected_countries:
    cy_f = cy_f[cy_f["country"].isin(selected_countries)]

count_col = "strong_earthquakes" if strong_only else "total_earthquakes"

# --- Top KPIs ---
total_eq = int(cy_f[count_col].sum())
total_tsu = int(cy_f["tsunami_count"].sum())
max_mag = float(cy_f["max_mag"].max()) if len(cy_f) > 0 else 0.0
top_country_df = cy_f.groupby("country", as_index=False)[count_col].sum().sort_values(count_col, ascending=False)
top_country = top_country_df.iloc[0]["country"] if len(top_country_df) > 0 else "N/A"

c1, c2, c3, c4 = st.columns(4)
c1.metric("Earthquakes (Filtered)", f"{total_eq:,}", "Mag ≥ 4.5" if strong_only else "All Magnitudes")
c2.metric("Tsunami Triggers", f"{total_tsu:,}")
c3.metric("Peak Magnitude", f"{max_mag:.1f}")
c4.metric("Top Country", top_country)

st.markdown("")

# --- Tabs ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🔴 Live USGS & NASA Satellite",
        "🏆 Top Countries & Preparedness",
        "🌐 3D Globe & Time-Lapse",
        "🚨 What-If Tsunami Simulator",
        "🤖 PySpark MLlib Arena",
    ]
)

# ==============================================================================
# TAB 1: LIVE USGS + NASA SATELLITE
# ==============================================================================
with tab1:
    lc1, lc2 = st.columns([2.2, 1])
    with lc1:
        feed_choice = st.radio("Live USGS Feed Window", list(USGS_FEEDS.keys()), horizontal=True)
    with lc2:
        if st.button("🔄 Refresh Live Feed", use_container_width=True):
            fetch_usgs_feed.clear()

    try:
        live_df, last_updated = fetch_usgs_feed(USGS_FEEDS[feed_choice])
        st.caption(f"Last Data Update (USGS GeoJSON): **{last_updated.strftime('%Y-%m-%d %H:%M:%S UTC')}** (auto-refreshes every 60s)")
    except Exception as exc:
        live_df = pd.DataFrame()
        st.warning(f"Could not reach USGS live feed right now ({exc}). Check your internet connection and click Refresh.")

    if len(live_df) > 0:
        X_live = live_df[["magnitude", "depth", "latitude", "longitude", "month"]]
        live_df["tsunami_risk_pct"] = (sim_model.predict_proba(X_live)[:, 1] * 100).round(1)
        live_df["alert_level"] = live_df["tsunami_risk_pct"].apply(
            lambda p: "🚨 CRITICAL" if p >= 60 else ("⚠️ WATCH" if p >= 30 else "✅ LOW")
        )
        live_df = live_df.sort_values(["tsunami_risk_pct", "magnitude"], ascending=False).reset_index(drop=True)

        lk1, lk2, lk3, lk4 = st.columns(4)
        lk1.metric("Live Detected Quakes", f"{len(live_df):,}")
        lk2.metric("Strongest Live Mag", f"{live_df['magnitude'].max():.1f}")
        high_risk_n = int((live_df["tsunami_risk_pct"] >= 30).sum())
        lk3.metric("Elevated / Critical Alerts", f"{high_risk_n:,}")
        lk4.metric("Latest Event (UTC)", live_df["time_utc"].max().strftime("%H:%M:%S"))

        if high_risk_n > 0:
            top_alert = live_df.iloc[0]
            st.error(
                f"🚨 **ACTIVE RISK ALERT:** M{top_alert['magnitude']:.1f} at **{top_alert['place']}** "
                f"(Depth: {top_alert['depth']:.1f} km) — Estimated Tsunami Risk: **{top_alert['tsunami_risk_pct']}%**"
            )

        nasa_layers = get_nasa_layers()
        nc1, nc2 = st.columns([1.3, 1.3])
        with nc1:
            layer_choice = st.radio("NASA GIBS Satellite Layer", list(nasa_layers.keys()), horizontal=True)
        with nc2:
            inspect_options = ["🌍 Global View (All Live Quakes)"] + [
                f"M{r.magnitude:.1f} | {r.place} (Risk {r.tsunami_risk_pct}%)" for r in live_df.head(25).itertuples()
            ]
            inspect_pick = st.selectbox("🔍 Zoom NASA Satellite to Epicenter", inspect_options)

        if inspect_pick == "🌍 Global View (All Live Quakes)":
            center = {"lat": 15.0, "lon": 10.0}
            zoom = 1.4
        else:
            idx = inspect_options.index(inspect_pick) - 1
            sel = live_df.iloc[idx]
            center = {"lat": float(sel["latitude"]), "lon": float(sel["longitude"])}
            zoom = 5.5

        live_df["plot_size"] = live_df["magnitude"].clip(lower=1.0) ** 1.5
        fig_nasa = px.scatter_map(
            live_df,
            lat="latitude",
            lon="longitude",
            color="alert_level",
            color_discrete_map={"✅ LOW": "#10B981", "⚠️ WATCH": "#F59E0B", "🚨 CRITICAL": "#F43F5E"},
            size="plot_size",
            size_max=18,
            hover_name="place",
            hover_data={
                "magnitude": True,
                "depth": True,
                "tsunami_risk_pct": True,
                "usgs_tsunami_flag": True,
                "plot_size": False,
            },
            center=center,
            zoom=zoom,
            height=540,
            title="Live USGS Earthquakes Overlaid on NASA GIBS Satellite Imagery",
        )
        fig_nasa.update_layout(
            map_style="white-bg",
            map_layers=[{"below": "traces", "sourcetype": "raster", "source": [nasa_layers[layer_choice]]}],
            margin=dict(l=0, r=0, t=40, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC"),
        )
        st.plotly_chart(fig_nasa, use_container_width=True)

        st.subheader("📡 Latest Detected Earthquakes (Scored Live by Random Forest)")
        show_cols = ["time_utc", "place", "magnitude", "depth", "tsunami_risk_pct", "alert_level", "usgs_tsunami_flag"]
        st.dataframe(live_df[show_cols], use_container_width=True, hide_index=True)
    elif len(live_df) == 0:
        st.info("No earthquakes reported in this feed window right now. Try **Last 24 Hours** or **Last 7 Days**.")

# ==============================================================================
# TAB 2: TOP COUNTRIES & PREPAREDNESS
# ==============================================================================
with tab2:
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
            all_df,
            x="total_earthquakes",
            y="country",
            orientation="h",
            title=f"Top {top_n} Countries (All Earthquakes — Sensor Density Effect)",
            labels={"total_earthquakes": "Total Earthquakes", "country": "Country"},
            color="total_earthquakes",
            color_continuous_scale="Blues",
            template="plotly_dark",
        )
        fig_all.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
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
            sig_df,
            x="strong_earthquakes",
            y="country",
            orientation="h",
            title=f"Top {top_n} Countries (Magnitude ≥ 4.5 — Ring of Fire)",
            labels={"strong_earthquakes": "Strong Earthquakes", "country": "Country"},
            color="strong_earthquakes",
            color_continuous_scale="Reds",
            template="plotly_dark",
        )
        fig_sig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sig, use_container_width=True)

    yr_agg = (
        cy_f.groupby("year", as_index=False)
        .agg(earthquakes=(count_col, "sum"), tsunamis=("tsunami_count", "sum"))
        .sort_values("year")
    )
    fig_y = go.Figure()
    fig_y.add_trace(
        go.Bar(x=yr_agg["year"], y=yr_agg["earthquakes"], name="Earthquakes", marker_color="#38BDF8", opacity=0.75)
    )
    fig_y.add_trace(
        go.Scatter(
            x=yr_agg["year"],
            y=yr_agg["tsunamis"],
            name="Tsunamis",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#F43F5E", width=3),
        )
    )
    fig_y.update_layout(
        title="Annual Earthquake Volume vs. Tsunami Events (1990–2026)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(title="Earthquakes"),
        yaxis2=dict(title="Tsunamis", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=380,
    )
    st.plotly_chart(fig_y, use_container_width=True)

    st.subheader("🛡️ Coastal Population Risk & Disaster Preparedness Recommendations")
    pr1, pr2 = st.columns(2)
    with pr1:
        st.info(
            "**High-Risk Populated Coastlines:**\n"
            "- **Pacific Ring of Fire:** Indonesia, Japan, Philippines, Chile, Papua New Guinea, and Alaska / U.S. West Coast.\n"
            "- **Regional Focus (Egypt):** 363 recorded earthquakes; shallow Gulf of Aqaba & Eastern Mediterranean zones require targeted coastal monitoring."
        )
    with pr2:
        st.success(
            "**Recommended Preparedness Actions:**\n"
            "1. Prioritize **early-warning sirens & evacuation routes** along shallow subduction coastlines.\n"
            "2. Trigger **automated coastal watches** for shallow (`< 70 km`) offshore earthquakes with `Magnitude ≥ 6.5`.\n"
            "3. Enforce **seismic-resilient building codes** for ports and coastal hospitals in `Mag ≥ 4.5` zones."
        )

# ==============================================================================
# TAB 3: 3D GLOBE & TIME-LAPSE
# ==============================================================================
with tab3:
    mc_left, mc_mid, mc_right = st.columns([1.2, 1.2, 1.6])
    with mc_left:
        proj_choice = st.radio("Map Projection", ["🌐 3D Globe", "🗺️ Flat Map"], horizontal=True)
    with mc_mid:
        animate_map = st.toggle("🎬 Animated Time-Lapse (1990–2026)", value=False)
    with mc_right:
        st.caption("Includes all historical tsunamis, all 363 Egypt quakes & sampled strong quakes (1990–2026).")

    mf = map_events[map_events["year"].between(year_range[0], year_range[1])].copy()
    if selected_countries:
        mf = mf[mf["country"].isin(selected_countries)]
    if tsunami_only:
        mf = mf[mf["tsunami"] == 1]

    mf = mf.sort_values(["year", "tsunami"])
    mf["Tsunami"] = mf["tsunami"].map({0: "No Tsunami", 1: "Tsunami"})
    mf["plot_size"] = mf["magnitude"].clip(lower=1.0) ** 1.6

    projection = "orthographic" if "3D" in proj_choice else "natural earth"

    geo_kwargs = dict(
        lat="latitude",
        lon="longitude",
        color="Tsunami",
        size="plot_size",
        size_max=16,
        color_discrete_map={"No Tsunami": "#38BDF8", "Tsunami": "#F43F5E"},
        hover_name="place",
        hover_data={"country": True, "magnitude": True, "depth": True, "year": True, "plot_size": False},
        opacity=0.75,
        projection=projection,
        template="plotly_dark",
        title="Global Seismic Activity & Tsunami Hotspots (1990–2026)",
    )
    if animate_map and len(mf) > 0:
        geo_kwargs["animation_frame"] = "year"

    fig_map = px.scatter_geo(mf, **geo_kwargs)
    fig_map.update_geos(
        showcountries=True,
        countrycolor="#334155",
        showcoastlines=True,
        coastlinecolor="#475569",
        showland=True,
        landcolor="#1E293B",
        showocean=True,
        oceancolor="#0B1120",
        bgcolor="rgba(0,0,0,0)",
    )
    fig_map.update_layout(height=580, margin=dict(l=0, r=0, t=40, b=0), paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_map, use_container_width=True)

    if len(mf) > 0:
        st.subheader("🔥 Top 10 Strongest Events in Current Filter")
        top10 = mf.sort_values("magnitude", ascending=False).head(10)[
            ["year", "country", "place", "magnitude", "depth", "Tsunami"]
        ]
        st.dataframe(top10, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: WHAT-IF TSUNAMI SIMULATOR
# ==============================================================================
with tab4:
    st.subheader("🚨 Interactive 'What-If' Tsunami Risk Simulator")
    st.markdown(
        "Simulate hypothetical earthquakes by adjusting **Magnitude**, **Depth**, and **Epicenter Location** "
        "to inspect tsunami risk and coastal consequences."
    )

    presets = {
        "Custom Input": None,
        "🇯🇵 2011 Tohoku, Japan (M9.1, Shallow Offshore)": (9.1, 29.0, 38.30, 142.37, 3, "Offshore"),
        "🇮🇩 2004 Indian Ocean, Sumatra (M9.1, Shallow Offshore)": (9.1, 30.0, 3.30, 95.98, 12, "Offshore"),
        "🇪🇬 1995 Gulf of Aqaba, Egypt (M7.2, Shallow Coastal)": (7.2, 10.0, 28.83, 34.80, 11, "Offshore"),
        "🇹🇷 2023 Turkey-Syria (M7.8, Inland Fault)": (7.8, 10.0, 37.22, 37.01, 2, "Inland"),
        "🇺🇸 California Micro-Quake (M2.5, Inland)": (2.5, 8.0, 36.77, -119.41, 6, "Inland"),
    }

    preset_choice = st.selectbox("⚡ Quick Historical Scenarios", list(presets.keys()))
    p_vals = presets[preset_choice]

    sc1, sc2 = st.columns([1.05, 1.35])
    with sc1:
        mag_in = st.slider("Earthquake Magnitude (Mw)", 1.0, 9.5, float(p_vals[0]) if p_vals else 8.5, 0.1)
        depth_in = st.slider("Earthquake Depth (km)", 0.0, 600.0, float(p_vals[1]) if p_vals else 25.0, 1.0)
        epicenter_type = st.radio(
            "Epicenter Setting",
            ["Offshore", "Inland"],
            index=0 if (not p_vals or p_vals[5] == "Offshore") else 1,
            horizontal=True,
        )
        lat_in = st.slider("Latitude (°)", -85.0, 85.0, float(p_vals[2]) if p_vals else 38.3, 0.1)
        lon_in = st.slider("Longitude (°)", -180.0, 180.0, float(p_vals[3]) if p_vals else 142.4, 0.1)
        month_in = st.slider("Month", 1, 12, int(p_vals[4]) if p_vals else 3)

    X_in = pd.DataFrame(
        [[mag_in, depth_in, lat_in, lon_in, month_in]],
        columns=["magnitude", "depth", "latitude", "longitude", "month"],
    )
    prob = float(sim_model.predict_proba(X_in)[0, 1]) * 100.0
    if epicenter_type == "Inland":
        prob = min(prob, 15.0)

    with sc2:
        if prob >= 60:
            st.error(
                f"🌊 **CRITICAL TSUNAMI WARNING ({prob:.1f}%)** — Shallow offshore mega-quake! "
                "Immediate coastal evacuation & floodgate activation recommended."
            )
        elif prob >= 30:
            st.warning(
                f"⚠️ **ELEVATED TSUNAMI WATCH ({prob:.1f}%)** — Moderate tsunami potential; "
                "verify with NOAA DART ocean buoys & alert coastal authorities."
            )
        else:
            st.success(
                f"✅ **LOW TSUNAMI RISK ({prob:.1f}%)** — "
                + ("Inland epicenter cannot displace ocean water." if epicenter_type == "Inland" else "Insufficient magnitude/shallow energy for major tsunami.")
            )

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob,
                number={"suffix": "%", "font": {"size": 42}},
                title={"text": "Estimated Tsunami Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#F43F5E" if prob >= 60 else ("#F59E0B" if prob >= 30 else "#10B981")},
                    "steps": [
                        {"range": [0, 30], "color": "rgba(16, 185, 129, 0.2)"},
                        {"range": [30, 60], "color": "rgba(245, 158, 11, 0.2)"},
                        {"range": [60, 100], "color": "rgba(244, 63, 94, 0.25)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            height=250,
            margin=dict(l=20, r=20, t=40, b=10),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        nasa_layers = get_nasa_layers()
        pin_df = pd.DataFrame({"lat": [lat_in], "lon": [lon_in], "label": [f"Simulated M{mag_in:.1f} ({epicenter_type})"]})
        fig_pin = px.scatter_map(
            pin_df,
            lat="lat",
            lon="lon",
            hover_name="label",
            center={"lat": lat_in, "lon": lon_in},
            zoom=4,
            height=230,
        )
        fig_pin.update_traces(marker=dict(size=16, color="#F43F5E"))
        fig_pin.update_layout(
            map_style="white-bg",
            map_layers=[{"below": "traces", "sourcetype": "raster", "source": [list(nasa_layers.values())[1]]}],
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pin, use_container_width=True)

# ==============================================================================
# TAB 5: PYSPARK MLLIB ARENA
# ==============================================================================
with tab5:
    st.subheader("PySpark MLlib Model Comparison (669,364 Untouched Test Earthquakes)")
    st.success(
        f"🏆 Best Overall Model: **{model_results.iloc[0]['Model']}** — "
        f"AUC-ROC: **{model_results.iloc[0]['AUC-ROC']}** | "
        f"AUC-PR: **{model_results.iloc[0]['AUC-PR']}** | "
        f"F1: **{model_results.iloc[0]['F1']}**"
    )
    st.dataframe(model_results, use_container_width=True, hide_index=True)

    mc1, mc2 = st.columns(2)
    with mc1:
        fig_pr = px.bar(
            model_results,
            x="Model",
            y="AUC-PR",
            color="Model",
            text="AUC-PR",
            title="AUC-PR (Key Metric for 0.044% Rare Tsunamis)",
            template="plotly_dark",
        )
        fig_pr.update_traces(textposition="outside")
        fig_pr.update_layout(
            yaxis_range=[0, float(model_results["AUC-PR"].max()) * 1.25],
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    with mc2:
        melted = model_results.melt(
            id_vars="Model",
            value_vars=["AUC-ROC", "Accuracy", "F1"],
            var_name="Metric",
            value_name="Score",
        )
        fig_zoom = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Overall Metrics (Zoomed: 0.97 – 1.00)",
            template="plotly_dark",
        )
        fig_zoom.update_layout(
            yaxis_range=[0.97, 1.002],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_zoom, use_container_width=True)

    mc3, mc4 = st.columns(2)
    with mc3:
        cm_mat = [[661510, 7537], [12, 305]]
        fig_cm = px.imshow(
            cm_mat,
            x=["Predicted: No Tsunami", "Predicted: Tsunami"],
            y=["Actual: No Tsunami", "Actual: Tsunami"],
            text_auto=True,
            color_continuous_scale="Teal",
            title="Random Forest Confusion Matrix (305 / 317 Tsunamis Caught)",
            template="plotly_dark",
        )
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cm, use_container_width=True)

    with mc4:
        fig_fi = px.bar(
            feature_imp.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            title="Random Forest Feature Importance",
            color="Importance",
            color_continuous_scale="Blues",
            template="plotly_dark",
        )
        fig_fi.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_fi, use_container_width=True)
