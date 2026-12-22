"""
tsunami_model.py - single source of truth for the tsunami-bulletin risk model.

Imported by BOTH train_tsunami_model.py (offline) and app.py (Streamlit Cloud), so the
features computed at training time and at serving time are identical (no train/serve skew).

Target semantics: tsunami == 1 means USGS/NOAA issued a tsunami information statement.
It is NOT "a destructive tsunami happened", so outputs are
P(tsunami bulletin | magnitude, depth, location) calibrated to catalog base rates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import BallTree

SEED = 42
EARTH_RADIUS_KM = 6371.0088
SHALLOW_KM = 70.0

RAW_COLS = ["magnitude", "depth", "latitude", "longitude"]
FEATURES = [
    "magnitude", "depth", "latitude", "longitude", "abs_latitude",
    "is_shallow", "mag_depth_ratio", "mag_sq", "dist_tsunami_zone_km",
]

# (low_inclusive, high_exclusive, n_to_keep). n_to_keep=None -> keep 100%.
NEG_STRATA = [
    (5.5, np.inf, None),
    (4.0, 5.5, 15_000),
    (2.5, 4.0, 8_000),
    (-np.inf, 2.5, 4_000),
]

# name, magnitude, depth_km, lat, lon, (min_prob, max_prob) sanity expectation
SANITY_EVENTS = [
    ("2011 Tohoku, Japan",        9.1, 29.0, 38.30,  142.37, (0.50, 1.00)),
    ("2004 Sumatra",              9.1, 30.0,  3.30,   95.98, (0.50, 1.00)),
    ("2023 Turkey-Syria",         7.8, 10.0, 37.22,   37.01, (0.00, 0.50)),
    ("Elfin Cove, Alaska M4.2",   4.2,  5.0, 58.57, -137.70, (0.00, 0.90)),
    ("Houston, Alaska M3.7",      3.7, 54.1, 61.55, -149.77, (0.00, 0.10)),
    ("California M2.5",           2.5,  8.0, 36.77, -119.41, (0.00, 0.01)),
]


# ----------------------------------------------------------------------------------------
# 1. Hard-negative sampling (training negatives ONLY) with inverse-sampling-rate weights
# ----------------------------------------------------------------------------------------
def hard_negative_sample(train_df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Keep all positives; stratified sample of negatives by magnitude band.

    Each row gets `sample_weight` = (#negatives in its band) / (#kept from that band).
    Without it, the sampled training set has a different class prior in every magnitude band,
    so any "calibrated" probability would be calibrated to the sampled world, not the catalog.
    """
    pos = train_df[train_df["tsunami"] == 1].copy()
    pos["sample_weight"] = 1.0
    neg = train_df[train_df["tsunami"] == 0]
    parts = [pos]
    for lo, hi, n_keep in NEG_STRATA:
        band = neg[(neg["magnitude"] >= lo) & (neg["magnitude"] < hi)]
        if band.empty:
            continue
        take = band if (n_keep is None or len(band) <= n_keep) else band.sample(n_keep, random_state=seed)
        take = take.copy()
        take["sample_weight"] = len(band) / len(take)
        parts.append(take)
    out = pd.concat(parts, ignore_index=True)
    # Shuffle so CV folds / calibrators never see rows ordered by stratum.
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------------------
# 2. Feature engineering
# ----------------------------------------------------------------------------------------
def build_tree(lat, lon) -> BallTree:
    """Haversine BallTree over tsunami epicentres (inputs in degrees)."""
    return BallTree(np.radians(np.column_stack([lat, lon])), metric="haversine")


def nearest_tsunami_km(tree: BallTree, lat, lon, leave_one_out: bool = False,
                       self_tol_km: float | None = None) -> np.ndarray:
    """Distance (km) to the nearest tree point.

    leave_one_out : query k=2 and take the 2nd neighbour (for points that ARE in the tree,
                    i.e. train positives, so a point never matches itself at 0 km).
    self_tol_km   : for sanity-checking known historical events that are in the tree: if the
                    nearest neighbour is closer than this, treat it as the event itself and use the 2nd.
    """
    q = np.radians(np.column_stack([lat, lon]))
    if leave_one_out:
        d, _ = tree.query(q, k=2)
        return d[:, 1] * EARTH_RADIUS_KM
    if self_tol_km is not None:
        d, _ = tree.query(q, k=2)
        d = d * EARTH_RADIUS_KM
        return np.where(d[:, 0] < self_tol_km, d[:, 1], d[:, 0])
    d, _ = tree.query(q, k=1)
    return d[:, 0] * EARTH_RADIUS_KM


def engineer_features(df: pd.DataFrame, tree: BallTree, in_tree: np.ndarray | None = None,
                      self_tol_km: float | None = None) -> pd.DataFrame:
    """Raw (magnitude, depth, latitude, longitude) -> model features. Index is preserved."""
    out = df[RAW_COLS].astype(float).copy()
    out["depth"] = out["depth"].clip(lower=0.0)
    out["abs_latitude"] = out["latitude"].abs()
    out["is_shallow"] = (out["depth"] < SHALLOW_KM).astype(int)
    out["mag_depth_ratio"] = out["magnitude"] / (out["depth"] + 10.0)
    out["mag_sq"] = out["magnitude"] ** 2

    lat, lon = out["latitude"].to_numpy(), out["longitude"].to_numpy()
    dist = np.empty(len(out))
    if in_tree is not None:
        in_tree = np.asarray(in_tree, dtype=bool)
        if in_tree.any():
            dist[in_tree] = nearest_tsunami_km(tree, lat[in_tree], lon[in_tree], leave_one_out=True)
        if (~in_tree).any():
            dist[~in_tree] = nearest_tsunami_km(tree, lat[~in_tree], lon[~in_tree])
    else:
        dist[:] = nearest_tsunami_km(tree, lat, lon, self_tol_km=self_tol_km)
    out["dist_tsunami_zone_km"] = dist
    return out[FEATURES]


# ----------------------------------------------------------------------------------------
# 3. Candidate models (isotonic-calibrated)
# ----------------------------------------------------------------------------------------
def make_candidates(seed: int = SEED) -> dict[str, CalibratedClassifierCV]:
    cv = lambda: StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)  # noqa: E731  (cv=3, shuffled)
    return {
        "RandomForest": CalibratedClassifierCV(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                   n_jobs=-1, random_state=seed),
            method="isotonic", cv=cv()),
        "HistGradientBoosting": CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, early_stopping=False,
                                           random_state=seed),
            method="isotonic", cv=cv()),
    }


def prepare_training_matrix(train_bal: pd.DataFrame, use_weights: bool = True):
    """train_bal needs: magnitude, depth, latitude, longitude, label, sample_weight."""
    y = train_bal["label"].to_numpy(dtype=int)
    pos = train_bal[y == 1]
    tree = build_tree(pos["latitude"].to_numpy(), pos["longitude"].to_numpy())
    X = engineer_features(train_bal, tree, in_tree=(y == 1))
    w = train_bal["sample_weight"].to_numpy(dtype=float) if use_weights else np.ones(len(y))
    return tree, X, y, w


def fit_model(name: str, X, y, w, seed: int = SEED):
    model = make_candidates(seed)[name]
    model.fit(X, y, sample_weight=w)
    return model


def fit_production_model(train_bal_path: str, model_name: str, seed: int = SEED):
    """Used by app.py inside @st.cache_resource: refit the winning model from the compact parquet."""
    train_bal = pd.read_parquet(train_bal_path)
    tree, X, y, w = prepare_training_matrix(train_bal)
    return fit_model(model_name, X, y, w, seed), tree


def predict_tsunami_probability(model, tree: BallTree, df: pd.DataFrame,
                                self_tol_km: float | None = None) -> np.ndarray:
    """P(tsunami bulletin) per row. Rows with missing inputs return NaN instead of crashing."""
    out = np.full(len(df), np.nan)
    ok = df[RAW_COLS].notna().all(axis=1).to_numpy()
    if ok.any():
        X = engineer_features(df.loc[ok], tree, self_tol_km=self_tol_km)
        out[ok] = model.predict_proba(X)[:, 1]
    return out


# ----------------------------------------------------------------------------------------
# 4. Auto Offshore/Inland detection & NOAA/PTWC physics-based tsunami hazard check
# ----------------------------------------------------------------------------------------
def classify_epicenter(lat: float, lon: float) -> str:
    """Automatically classify coordinates as 'Inland' or 'Offshore' using global-land-mask."""
    from global_land_mask import globe

    return "Inland" if bool(globe.is_land(float(lat), float(lon))) else "Offshore"


def physics_tsunami_score(magnitude: float, depth_km: float, epicenter_setting: str) -> float:
    """Smooth physics-based tsunami hazard index in [0, 100] (heuristic, not an official forecast).

    Combines a logistic magnitude curve (centered near Mw 6.8) with smooth depth attenuation
    (shallow <70 km retains most energy; deep >200 km drops sharply) and returns ~0 for inland quakes.
    """
    if epicenter_setting != "Offshore":
        return 0.0
    mag = float(magnitude)
    dep = max(0.0, float(depth_km))
    mag_factor = 1.0 / (1.0 + np.exp(-(mag - 6.8) / 0.55))
    depth_factor = 1.0 / (1.0 + (dep / 85.0) ** 2.2)
    return round(float(100.0 * mag_factor * depth_factor), 1)


def physics_tsunami_hazard(magnitude: float, depth_km: float, epicenter_setting: str) -> tuple[str, str]:
    """NOAA/PTWC-inspired physical tsunami potential check independent of historical basin labels."""
    is_offshore = epicenter_setting == "Offshore"
    mag = float(magnitude)
    dep = max(0.0, float(depth_km))

    if is_offshore and mag >= 7.5 and dep < SHALLOW_KM:
        return (
            "CRITICAL",
            f"Shallow offshore mega-quake (Mw {mag:.1f}, {dep:.0f} km deep). "
            "Capable of generating a destructive tsunami regardless of historical basin labels.",
        )
    if is_offshore and mag >= 6.5 and dep < SHALLOW_KM:
        return (
            "WATCH",
            f"Shallow offshore strong quake (Mw {mag:.1f}, {dep:.0f} km deep). "
            "A local or regional tsunami is physically possible; monitor DART buoys.",
        )
    if not is_offshore:
        return (
            "LOW",
            "Inland epicenter — direct seafloor displacement is unlikely (coastal landslides may still pose localized risk).",
        )
    if dep >= SHALLOW_KM:
        return (
            "LOW",
            f"Deep hypocenter ({dep:.0f} km >= 70 km) transfers much less energy to the seafloor.",
        )
    return (
        "LOW",
        f"Magnitude (Mw {mag:.1f}) is below the NOAA/PTWC regional tsunami watch threshold (Mw 6.5).",
    )
