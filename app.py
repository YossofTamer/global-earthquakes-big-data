import html
import json
import urllib.request

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tsunami_model import (
    classify_epicenter,
    fit_production_model,
    nearest_tsunami_km,
    physics_tsunami_hazard,
    physics_tsunami_score,
    predict_tsunami_probability,
)

st.set_page_config(
    page_title="Global Seismic & Tsunami Command Center (1990–2026)",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Mission-control theme ---
CYAN, RED, AMBER, GREEN = "#00D4FF", "#F43F5E", "#F59E0B", "#10B981"

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@600;700&display=swap');
.stApp { background: radial-gradient(1200px 500px at 50% -10%, #12305a 0%, #0B1120 60%); }
.block-container { max-width: 1880px; padding: 2.8rem 2.2rem 2rem; }
.stApp p, .stApp label, .stApp li { font-family: 'Barlow', system-ui, sans-serif; }
h1, h2, h3, [data-testid="stMetricValue"] { font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; }
h3 { border-bottom: 1px solid rgba(0,212,255,.18); padding-bottom: .4rem; }
section[data-testid="stSidebar"] { border-right: 1px solid rgba(0,212,255,.18); }

.masthead { border-top: 2px solid #00D4FF; border-bottom: 1px solid rgba(0,212,255,.2); padding: .7rem 0 0; margin-bottom: .9rem; }
.masthead h1 { font-size: 2.9rem; line-height: 1.05; margin: 0; padding: 0; color: #F8FAFC; }
.masthead p { color: #9FB3CC; margin: .2rem 0 0; }
.trace { display: block; width: 100%; height: 30px; }

.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 1rem; }
.kpi, [data-testid="stMetric"] {
  background: rgba(17,24,39,.6); backdrop-filter: blur(10px);
  border: 1px solid rgba(148,163,184,.18); border-left: 4px solid var(--accent, #00D4FF);
  border-radius: 8px; padding: 12px 18px; box-shadow: inset 24px 0 40px -34px var(--accent, #00D4FF);
}
.kpi, [data-testid="stMetric"] { transition: transform .18s ease, border-color .18s ease; }
.kpi:hover, [data-testid="stMetric"]:hover { transform: translateY(-2px); border-color: rgba(0,212,255,.45); }
.kpi span { color: #9FB3CC; font-size: .95rem; }
.kpi b { display: block; font: 700 2.6rem/1.1 'Barlow Condensed', 'Arial Narrow', sans-serif; color: #F8FAFC; }
.kpi small { color: var(--accent); }

[data-testid="stTabs"] [role="tablist"] { gap: 6px; flex-wrap: wrap; align-items: stretch; }
[data-testid="stTabs"] [role="tab"] { padding: .5rem 1.1rem; border-radius: 6px 6px 0 0; background: rgba(17,24,39,.55); transition: background .15s ease; }
[data-testid="stTabs"] [role="tab"]:hover { background: rgba(0,212,255,.09); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: rgba(0,212,255,.14); box-shadow: inset 0 2px 0 #00D4FF; }

.alert { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; padding: .8rem 1rem; margin: .4rem 0 .8rem;
  border: 1px solid var(--c); border-radius: 8px; background: rgba(17,24,39,.75); }
.badge { background: var(--c); color: #0B1120; font-weight: 700; padding: .2rem .7rem; border-radius: 4px; white-space: nowrap; }
.badge.pulse { animation: pulse 1.4s ease-in-out infinite; }
@keyframes pulse { 50% { box-shadow: 0 0 0 7px rgba(244,63,94,.25); } }
@media (prefers-reduced-motion: reduce) { .badge.pulse { animation: none; } }
.alert > span:last-child { flex: 1 1 240px; min-width: 0; }
.alert.stacked { flex-direction: column; align-items: flex-start; justify-content: flex-start; min-height: 9.5rem; }
.alert.stacked > span:last-child { flex: 0 0 auto; }
.panel { background: rgba(17,24,39,.65); border: 1px solid rgba(148,163,184,.18); border-left: 4px solid var(--accent, #00D4FF);
  border-radius: 8px; padding: .9rem 1.2rem; margin-bottom: .8rem; line-height: 1.55; overflow-wrap: anywhere; }
.panel h4 { margin: 0 0 .4rem; padding: 0; color: #F8FAFC; }
.panel ul, .panel ol { margin: 0; padding-left: 1.2rem; }
.gauge-title { text-align: center; font-weight: 600; color: #E2E8F0; min-height: 3rem; }
button:focus-visible, [role="tab"]:focus-visible { outline: 2px solid #00D4FF !important; outline-offset: 2px; }
@media (min-width: 1700px) { .masthead h1 { font-size: 3.3rem; } .kpi b { font-size: 3rem; } .stApp p, .stApp li { font-size: 1.05rem; } }
@media (prefers-reduced-motion: reduce) { .kpi, [data-testid="stMetric"] { transition: none; } }
@media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
</style>
""",
    unsafe_allow_html=True,
)


def show(fig, height=None):
    """Apply one consistent dark style to every Plotly chart."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Barlow, sans-serif", color="#E2E8F0"),
        hoverlabel=dict(bgcolor="#111827", bordercolor=CYAN, font_size=13),
        legend=dict(bgcolor="rgba(0,0,0,0)", title_text=""),
    )
    if fig.layout.title.text:
        fig.update_layout(title_font=dict(size=17))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None)


def alert(level: str, color: str, message: str, pulse: bool = False, stacked: bool = False):
    """Broadcast-style alert strip. `message` must already be HTML-safe."""
    st.markdown(
        f'<div class="alert {"stacked" if stacked else ""}" style="--c:{color}">'
        f'<span class="badge {"pulse" if pulse else ""}">{level}</span><span>{message}</span></div>',
        unsafe_allow_html=True,
    )


def panel(body: str, color: str = CYAN):
    """Wrapping text card. `body` must already be HTML-safe."""
    st.markdown(f'<div class="panel" style="--accent:{color}">{body}</div>', unsafe_allow_html=True)


def gauge(value: float, color: str, title: str, low: float, high: float):
    """Gauge with its title in HTML, so Plotly never clips it."""
    st.markdown(f'<div class="gauge-title">{title}</div>', unsafe_allow_html=True)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 34}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, low], "color": "rgba(16, 185, 129, 0.2)"},
                    {"range": [low, high], "color": "rgba(245, 158, 11, 0.2)"},
                    {"range": [high, 100], "color": "rgba(244, 63, 94, 0.25)"},
                ],
            },
        )
    )
    fig.update_layout(margin=dict(l=34, r=34, t=20, b=10))
    show(fig, 210)


@st.cache_data
def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def export_button(df: pd.DataFrame, label: str, file_name: str):
    st.download_button(
        label, to_csv(df), file_name=file_name, mime="text/csv",
        disabled=df.empty, on_click="ignore", key=f"export_{file_name}",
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


@st.cache_resource(show_spinner="Fitting calibrated tsunami-bulletin model (first load only)...")
def load_risk_model():
    with open("data_processed/model_card.json", encoding="utf-8") as f:
        card = json.load(f)
    model, tree = fit_production_model("data_processed/sim_train_bal.parquet", card["winner"])
    return model, tree, card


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
        raw_time = props.get("time")
        if mag is None or raw_time is None or coords[0] is None or coords[1] is None:
            continue
        t_utc = pd.to_datetime(raw_time, unit="ms", utc=True)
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
    return {
        "🌊 NASA Ocean Bathymetry & Trenches": (
            "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            "BlueMarble_ShadedRelief_Bathymetry/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpg"
        ),
        "🛰️ NASA True-Color Satellite": (
            "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            "BlueMarble_NextGeneration/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpg"
        ),
        "🌃 NASA Earth at Night (Coastal Population)": (
            "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/"
            "VIIRS_Black_Marble/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.png"
        ),
    }


country_year, map_events, model_results, feature_imp = load_data()
risk_model, risk_tree, model_card = load_risk_model()

# Country totals and the map sample can end in different years, so read both from the data.
min_yr, cat_end = int(country_year["year"].min()), int(country_year["year"].max())
map_end = int(map_events["year"].max())
max_yr = max(cat_end, map_end)

# --- Header ---
pts = " ".join(
    f"{x},{15 + (13 * (-1) ** (x // 6) * max(0, 1 - abs(x - 760) / 150) if 610 < x < 910 else 2 * (-1) ** (x // 12))}"
    for x in range(0, 1201, 6)
)
st.markdown(
    f'''<div class="masthead"><h1>Global Seismic &amp; Tsunami Command Center</h1>
<p>{int(country_year["total_earthquakes"].sum()):,} cleaned earthquakes in country totals ({min_yr}–{cat_end}), map events to {map_end}. Apache Spark MLlib, live USGS feeds and NASA GIBS imagery.</p>
<svg class="trace" viewBox="0 0 1200 30" preserveAspectRatio="none" aria-hidden="true">
<polyline points="{pts}" fill="none" stroke="{CYAN}" stroke-width="1.2" opacity=".65"/></svg></div>''',
    unsafe_allow_html=True,
)

# --- Sidebar Filters ---
st.sidebar.header("Historical filters")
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
if year_range[0] > cat_end:
    cat_label = "No country totals for these years"
else:
    cat_label = f"{year_range[0]}–{min(year_range[1], cat_end)}"

total_eq = int(cy_f[count_col].sum())
total_tsu = int(cy_f["tsunami_count"].sum())
peak_mag = f"{cy_f['max_mag'].max():.1f}" if len(cy_f) > 0 else "—"
top_country_df = cy_f.groupby("country", as_index=False)[count_col].sum().sort_values(count_col, ascending=False)
top_country = top_country_df.iloc[0]["country"] if total_eq > 0 else "N/A"

kpis = [
    ("Filtered earthquakes", f"{total_eq:,}", "Mag ≥ 4.5" if strong_only else "All magnitudes", CYAN),
    ("Tsunami triggers", f"{total_tsu:,}", cat_label, RED),
    ("Peak magnitude", peak_mag, "Largest in selection", AMBER),
    ("Top country", html.escape(str(top_country)), "By earthquake count", GREEN),
]
cards = "".join(
    f'<div class="kpi" style="--accent:{c}"><span>{label}</span><b>{value}</b><small>{note}</small></div>'
    for label, value, note, c in kpis
)
st.markdown(f'<div class="kpis">{cards}</div>', unsafe_allow_html=True)

if year_range[1] > cat_end:
    st.caption(
        f"ℹ️ Country totals end partway through {cat_end}. Later events (to {map_end}) appear only "
        "on the globe, as sampled Mag ≥ 4.5 and tsunami events."
    )

sanity_rows = "\n".join(
    f"| {c['event']} | {c['prob']:.1%} | {c['expected']} | {c['status']} |" for c in model_card["sanity_checks"]
)
with st.expander("📘 Data & Methodology: how ML and Physics scoring differ"):
    how1, how2 = st.columns(2)
    with how1:
        st.markdown(
            f"""
**Catalog ML ({model_card['winner']}, calibrated)**
- Answers: *how likely is USGS to issue a tsunami information statement?* This is not the chance of a destructive tsunami.
- Trained on the USGS tsunami-flagged era (`{model_card.get('label_era_start', '2013-02-01')}` onward, removing pre-2013 unflagged rows) using **{len(model_card.get('features', []))} engineered features**: seismic depth/magnitude ratios, coastline & ocean distance (`global-land-mask`), seafloor displacement energy proxy, 3D spherical coordinates, and multi-scale tsunami-corridor density.
- Alert levels: CRITICAL ≥ 25%, WATCH ≥ 5%, LOW below 5%.

**Physics Hazard Index (heuristic)**
- Smooth curve: rises with magnitude (midpoint Mw 6.8), falls with depth; 0 for inland epicentres.
- Badge rule: offshore and shallower than 70 km, CRITICAL from Mw 7.5 and WATCH from Mw 6.5.
- Independent physical guardrail (not a probability or official forecast).
"""
        )
    with how2:
        st.markdown(
            f"**Model sanity checks** (from `model_card.json`)\n\n"
            f"| Event | ML probability | Expected | Status |\n|---|---|---|---|\n{sanity_rows}"
        )
        n_pass = sum(1 for c in model_card["sanity_checks"] if c["status"] == "PASS")
        n_tot = len(model_card["sanity_checks"])
        st.caption(
            f"{n_pass}/{n_tot} historical & live sanity checks pass. "
            "The NOAA/PTWC physics check is still shown beside ML as an independent basin-agnostic safeguard."
        )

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
        if st.button("🔄 Refresh Live Feed", width="stretch"):
            fetch_usgs_feed.clear()

    feed_ok = True
    try:
        live_df, last_updated = fetch_usgs_feed(USGS_FEEDS[feed_choice])
        st.caption(f"Last Data Update (USGS GeoJSON): **{last_updated.strftime('%Y-%m-%d %H:%M:%S UTC')}** (auto-refreshes every 60s)")
    except Exception as exc:
        live_df = pd.DataFrame()
        feed_ok = False
        st.warning(f"Could not reach USGS live feed right now ({exc}). Check your internet connection and click Refresh.")

    if len(live_df) > 0:
        live_df["tsunami_risk_pct"] = (
            predict_tsunami_probability(risk_model, risk_tree, live_df) * 100.0
        ).round(2)
        live_df["alert_level"] = live_df["tsunami_risk_pct"].apply(
            lambda p: "🚨 CRITICAL" if p >= 25 else ("⚠️ WATCH" if p >= 5 else "✅ LOW")
        )
        live_df = live_df.sort_values(["tsunami_risk_pct", "magnitude"], ascending=False).reset_index(drop=True)

        lk1, lk2, lk3, lk4 = st.columns(4)
        lk1.metric("Live Detected Quakes", f"{len(live_df):,}")
        lk2.metric("Strongest Live Mag", f"{live_df['magnitude'].max():.1f}")
        high_risk_n = int((live_df["tsunami_risk_pct"] >= 5).sum())
        lk3.metric("Elevated / Critical Alerts", f"{high_risk_n:,}")
        lk4.metric("Latest Event (UTC)", live_df["time_utc"].max().strftime("%H:%M:%S"))

        if high_risk_n > 0:
            top_alert = live_df.iloc[0]
            critical = top_alert["tsunami_risk_pct"] >= 25
            alert(
                "CRITICAL" if critical else "WATCH",
                RED if critical else AMBER,
                f"M{top_alert['magnitude']:.1f} at <b>{html.escape(top_alert['place'])}</b>, depth "
                f"{top_alert['depth']:.1f} km. Calibrated bulletin risk: <b>{top_alert['tsunami_risk_pct']:.2f}%</b>",
                pulse=critical,
            )

        nasa_layers = get_nasa_layers()
        nc1, nc2 = st.columns([1.3, 1.3])
        with nc1:
            layer_choice = st.radio("NASA GIBS Satellite Layer", list(nasa_layers.keys()), horizontal=True)
        with nc2:
            quakes = list(live_df.head(25).itertuples())
            inspect_pick = st.selectbox(
                "🔍 Zoom NASA Satellite to Epicenter",
                range(-1, len(quakes)),
                format_func=lambda i: "🌍 Global View (All Live Quakes)"
                if i < 0
                else f"M{quakes[i].magnitude:.1f} | {quakes[i].place} (Risk {quakes[i].tsunami_risk_pct}%)",
            )

        if inspect_pick < 0:
            center = {"lat": 15.0, "lon": 10.0}
            zoom = 1.4
        else:
            sel = live_df.iloc[inspect_pick]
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
        )
        show(fig_nasa, 620)

        st.subheader(f"📡 Latest Detected Earthquakes (Scored Live by {model_card['winner']})")
        display_live = live_df.rename(columns={"usgs_tsunami_flag": "USGS Bulletin", "tsunami_risk_pct": "Model Risk (%)"})
        show_cols = ["time_utc", "place", "magnitude", "depth", "Model Risk (%)", "alert_level", "USGS Bulletin"]
        st.dataframe(
            display_live[show_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "time_utc": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                "place": st.column_config.TextColumn("Place", width="large"),
                "magnitude": st.column_config.NumberColumn("Magnitude", format="%.1f"),
                "depth": st.column_config.NumberColumn("Depth (km)", format="%.1f"),
                "alert_level": "Alert",
                "Model Risk (%)": st.column_config.NumberColumn(format="%.2f%%"),
                "USGS Bulletin": st.column_config.CheckboxColumn(),
            },
        )
        st.caption(
            "Model risk = calibrated P(USGS issues a tsunami information statement | magnitude, depth, location). "
            "Not an official tsunami warning."
        )
        export_button(display_live[show_cols], "⬇️ Export Live Feed CSV", "live_quakes.csv")
    elif feed_ok:
        st.info("No earthquakes reported in this feed window right now. Try **Last 24 Hours** or **Last 7 Days**.")

# ==============================================================================
# TAB 2: TOP COUNTRIES & PREPAREDNESS
# ==============================================================================
with tab2:
    ctl1, ctl2 = st.columns([3, 1])
    with ctl1:
        top_n = st.slider("Top N Countries", 5, 25, 15)
    with ctl2:
        export_button(cy_f, "⬇️ Export Filtered CSV", "country_year_filtered.csv")
    if cy_f.empty:
        st.info(f"No country totals match these filters. Totals cover {min_yr}–{cat_end}; widen the year range or clear the countries.")
    col1, col2 = st.columns(2) if not cy_f.empty else (st.empty(), st.empty())

    if not cy_f.empty:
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
            show(fig_all)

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
            show(fig_sig)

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
            title=f"Annual Earthquake Volume vs. Tsunami Events ({cat_label})",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(title="Earthquakes"),
            yaxis2=dict(title="Tsunamis", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=380,
        )
        show(fig_y)

    st.subheader("🛡️ Coastal Population Risk & Disaster Preparedness Recommendations")
    egypt_n = int(country_year.loc[country_year["country"] == "Egypt", "total_earthquakes"].sum())
    pr1, pr2 = st.columns(2)
    with pr1:
        panel(
            "<h4>High-Risk Populated Coastlines</h4><ul>"
            "<li><b>Pacific Ring of Fire:</b> Indonesia, Japan, Philippines, Chile, Papua New Guinea, and Alaska / U.S. West Coast.</li>"
            f"<li><b>Regional Focus (Egypt):</b> {egypt_n:,} recorded earthquakes ({min_yr}–{cat_end}); shallow Gulf of Aqaba "
            "&amp; Eastern Mediterranean zones require targeted coastal monitoring.</li></ul>",
            AMBER,
        )
    with pr2:
        panel(
            "<h4>Recommended Preparedness Actions</h4><ol>"
            "<li>Prioritize <b>early-warning sirens &amp; evacuation routes</b> along shallow subduction coastlines.</li>"
            "<li>Trigger <b>automated coastal watches</b> for shallow (&lt; 70 km) offshore earthquakes with Magnitude ≥ 6.5.</li>"
            "<li>Enforce <b>seismic-resilient building codes</b> for ports and coastal hospitals in Mag ≥ 4.5 zones.</li></ol>",
            GREEN,
        )

# ==============================================================================
# TAB 3: 3D GLOBE & TIME-LAPSE
# ==============================================================================
with tab3:
    mc_left, mc_mid, mc_right = st.columns([1.2, 1.2, 1.6])
    with mc_left:
        proj_choice = st.radio("Map Projection", ["🌐 3D Globe", "🗺️ Flat Map"], horizontal=True)
    with mc_mid:
        animate_map = st.toggle(f"🎬 Animated Time-Lapse ({min_yr}–{map_end})", value=False)
    with mc_right:
        egypt_map_n = int((map_events["country"] == "Egypt").sum())
        st.caption(f"Includes all historical tsunamis, all {egypt_map_n:,} Egypt quakes & sampled strong quakes ({min_yr}–{map_end}).")

    mf = map_events[map_events["year"].between(year_range[0], year_range[1])].copy()
    if selected_countries:
        mf = mf[mf["country"].isin(selected_countries)]
    if tsunami_only:
        mf = mf[mf["tsunami"] == 1]

    mf = mf.sort_values(["year", "tsunami"])
    mf["Tsunami"] = mf["tsunami"].map({0: "No Tsunami", 1: "Tsunami"})
    mf["plot_size"] = mf["magnitude"].clip(lower=1.0) ** 1.6

    if mf.empty:
        st.info("No map events match these filters. Widen the year range, clear the countries or turn off Tsunami Events Only.")
    else:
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
            title=f"Global Seismic Activity & Tsunami Hotspots ({year_range[0]}–{year_range[1]})",
        )
        if animate_map and len(mf) > 0:
            geo_kwargs["animation_frame"] = "year"

        plot_df = mf
        if "animation_frame" in geo_kwargs:
            grid = pd.MultiIndex.from_product(
                [sorted(mf["year"].unique()), ["No Tsunami", "Tsunami"]], names=["year", "Tsunami"]
            ).to_frame(index=False).assign(plot_size=0.0)
            plot_df = pd.concat([grid, mf], ignore_index=True).sort_values("year", kind="stable")
            geo_kwargs["category_orders"] = {"Tsunami": ["No Tsunami", "Tsunami"]}

        fig_map = px.scatter_geo(plot_df, **geo_kwargs)
        fig_map.update_geos(
            showcountries=True,
            countrycolor="#334155",
            showcoastlines=True,
            coastlinecolor="#475569",
            showland=True,
            landcolor="#1E293B",
            showocean=True,
            oceancolor="#08182F",
            bgcolor="rgba(0,0,0,0)",
        )
        fig_map.update_layout(height=580, margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=0, x=0))
        show(fig_map, 650)

        st.subheader("🔥 Top 10 Strongest Events in Current Filter")
        top10 = mf.sort_values("magnitude", ascending=False).head(10)[
            ["year", "country", "place", "magnitude", "depth", "Tsunami"]
        ]
        st.dataframe(top10, width="stretch", hide_index=True)
        export_button(mf.drop(columns=["plot_size"]), "⬇️ Export Filtered CSV", "map_events_filtered.csv")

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
        "🇪🇬 Nile Delta Offshore, Egypt (M9.5, hypothetical stress test)": (9.5, 8.0, 31.90, 31.30),
        "🇯🇵 2011 Tohoku, Japan (M9.1, Shallow Offshore)": (9.1, 29.0, 38.30, 142.37),
        "🇮🇩 2004 Indian Ocean, Sumatra (M9.1, Shallow Offshore)": (9.1, 30.0, 3.30, 95.98),
        "🇪🇬 1995 Gulf of Aqaba, Egypt (M7.2, Shallow Coastal)": (7.2, 10.0, 28.83, 34.80),
        "🇹🇷 2023 Turkey-Syria (M7.8, Inland Fault)": (7.8, 10.0, 37.22, 37.01),
        "🇺🇸 California Micro-Quake (M2.5, Inland)": (2.5, 8.0, 36.77, -119.41),
    }

    preset_choice = st.selectbox("⚡ Quick Historical Scenarios", list(presets.keys()))
    p_vals = presets[preset_choice]

    sc1, sc2 = st.columns([1.05, 1.35])
    with sc1:
        mag_in = st.slider("Earthquake Magnitude (Mw)", 1.0, 9.5, float(p_vals[0]) if p_vals else 8.5, 0.1, key=f"mag_{preset_choice}")
        depth_in = st.slider("Earthquake Depth (km)", 0.0, 600.0, float(p_vals[1]) if p_vals else 25.0, 1.0, key=f"depth_{preset_choice}")
        lat_in = st.slider("Latitude (°)", -85.0, 85.0, float(p_vals[2]) if p_vals else 38.3, 0.1, key=f"lat_{preset_choice}")
        lon_in = st.slider("Longitude (°)", -180.0, 180.0, float(p_vals[3]) if p_vals else 142.4, 0.1, key=f"lon_{preset_choice}")

        epicenter_type = classify_epicenter(lat_in, lon_in)
        dist_km = float(nearest_tsunami_km(risk_tree, [lat_in], [lon_in])[0])
        setting = "🌊 Offshore (Ocean/Sea)" if epicenter_type == "Offshore" else "⛰️ Inland (Land)"
        panel(
            f"<b>Auto-Detected Epicenter: {setting}</b><br>"
            f"{dist_km:,.0f} km from the nearest historical USGS tsunami label",
            CYAN if epicenter_type == "Offshore" else AMBER,
        )

    X_in = pd.DataFrame(
        [{"magnitude": mag_in, "depth": depth_in, "latitude": lat_in, "longitude": lon_in}]
    )
    prob = float(predict_tsunami_probability(risk_model, risk_tree, X_in)[0]) * 100.0
    phys_tier, phys_reason = physics_tsunami_hazard(mag_in, depth_in, epicenter_type)
    phys_score = physics_tsunami_score(mag_in, depth_in, epicenter_type)
    phys_color = RED if phys_tier == "CRITICAL" else (AMBER if phys_tier == "WATCH" else GREEN)

    with sc2:
        # Side-by-side comparison: Catalog ML Score vs. Physics-Based Hazard Tier & %
        res_ml, res_phys = st.columns(2)
        with res_ml:
            ml_tier = "CRITICAL" if prob >= 25 else ("WATCH" if prob >= 5 else "LOW")
            ml_color = RED if ml_tier == "CRITICAL" else (AMBER if ml_tier == "WATCH" else GREEN)
            alert(
                f"ML: {ml_tier} ({prob:.1f}%)",
                ml_color,
                f"<b>Catalog ML:</b> P(USGS bulletin) = <b>{prob:.1f}%</b>"
                + ("<br>⚠️ Little training evidence this far out; read the physics check." if dist_km > 500 else ""),
                pulse=(ml_tier == "CRITICAL"),
                stacked=True,
            )
            gauge(prob, ml_color, "Catalog ML: P(USGS Tsunami Bulletin)", 5, 25)

        with res_phys:
            alert(
                f"PHYSICS: {phys_tier} ({phys_score:.1f}%)",
                phys_color,
                f"<b>NOAA/PTWC-inspired rule:</b> {html.escape(phys_reason)}",
                pulse=(phys_tier == "CRITICAL"),
                stacked=True,
            )
            gauge(phys_score, phys_color, "Physics Hazard Index (heuristic)", 30, 70)

        nasa_layers = get_nasa_layers()
        pin_df = pd.DataFrame({"lat": [lat_in], "lon": [lon_in], "label": [f"Simulated M{mag_in:.1f} ({epicenter_type})"]})
        fig_pin = px.scatter_map(
            pin_df,
            lat="lat",
            lon="lon",
            hover_name="label",
            center={"lat": lat_in, "lon": lon_in},
            zoom=4,
            height=260,
        )
        fig_pin.update_traces(marker=dict(size=16, color="#F43F5E"))
        fig_pin.update_layout(
            map_style="white-bg",
            map_layers=[{"below": "traces", "sourcetype": "raster", "source": [nasa_layers["🌊 NASA Ocean Bathymetry & Trenches"]]}],
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        show(fig_pin)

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
    st.dataframe(model_results, width="stretch", hide_index=True)
    live_metrics = model_card["metrics"][model_card["winner"]]
    st.caption(
        f"This is the Spark MLlib comparison. Live and What-If scores come from the separate 16-feature scikit-learn "
        f"{model_card['winner']} model (AUC-PR {live_metrics['AUC-PR']:.3f}, Brier skill {live_metrics['Brier skill vs base rate']:.3f} "
        f"on its {model_card['n_test_rows']:,}-event 2013+ hold-out test set)."
    )

    mc1, mc2 = st.columns(2)
    with mc1:
        fig_pr = px.bar(
            model_results,
            x="Model",
            y="AUC-PR",
            color="Model",
            text="AUC-PR",
            title="AUC-PR (Key Metric for Rare Tsunami Class)",
            template="plotly_dark",
        )
        fig_pr.update_traces(textposition="outside")
        fig_pr.update_layout(
            yaxis_range=[0, float(model_results["AUC-PR"].max()) * 1.25],
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        show(fig_pr)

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
            title="Overall Metrics, Weighted F1 (Zoomed: 0.97 – 1.00)",
            template="plotly_dark",
        )
        fig_zoom.update_layout(
            yaxis_range=[0.97, 1.002],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        show(fig_zoom)

    mc3, mc4 = st.columns(2)
    with mc3:
        cm_mat = [[661510, 7537], [12, 305]]
        row_share = [[v / sum(row) for v in row] for row in cm_mat]
        fig_cm = px.imshow(
            row_share,
            x=["Predicted: No Tsunami", "Predicted: Tsunami"],
            y=["Actual: No Tsunami", "Actual: Tsunami"],
            color_continuous_scale="Teal",
            zmin=0,
            zmax=1,
            title="Random Forest Confusion Matrix (305 / 317 Tsunamis Caught)",
        )
        fig_cm.update_traces(
            text=[[f"{v:,}" for v in row] for row in cm_mat],
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>Count: %{text}<br>Share of row: %{z:.1%}<extra></extra>",
        )
        fig_cm.update_layout(coloraxis_colorbar=dict(tickformat=".0%", title="Row share"))
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        show(fig_cm)
        tn, fp, fn, tp = (v for row in cm_mat for v in row)
        st.caption(
            f"Recall {tp / (tp + fn):.1%}, precision {tp / (tp + fp):.1%}, tsunami-class F1 {2 * tp / (2 * tp + fp + fn):.3f}. "
            "The model catches nearly every flagged event at the cost of many false alarms. "
            "Accuracy and weighted F1 look high mostly because non-tsunami events dominate."
        )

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
        show(fig_fi)