#!/usr/bin/env python
"""
Offline training + evaluation for the calibrated tsunami-bulletin model.

    python train_tsunami_model.py                         # spec'd stratified 80/20 split
    python train_tsunami_model.py --split temporal        # train <= 2018, test >= 2019 (honest robustness check)
    python train_tsunami_model.py --no-ipw                # ablation only (nothing is saved)

Writes (compact, Streamlit-Cloud friendly, no pickles / joblib):
    data_processed/sim_train_bal.parquet   magnitude, depth, latitude, longitude, label, sample_weight
    data_processed/model_card.json         winner name, metrics, sanity checks, data counts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from tsunami_model import (FEATURES, LABEL_ERA_START, NEG_STRATA, RAW_COLS,
                           SANITY_EVENTS, SEED, engineer_features, fit_model,
                           hard_negative_sample, make_candidates,
                           prepare_training_matrix, predict_tsunami_probability)

EXPECTED_CLEAN_ROWS = 3_344_713          # from the PySpark notebook (main CSV only)
POST_CUTOFF = pd.Timestamp("2023-07-29", tz="UTC")
RENAMES = {"magnitudo": "magnitude", "mag": "magnitude", "type": "data_type",
           "lat": "latitude", "lon": "longitude"}


# ------------------------------------------------------------------------------ data loading
def parse_time(df: pd.DataFrame) -> pd.Series:
    for c in ("date", "time"):
        if c in df.columns:
            s = df[c]
            if pd.api.types.is_numeric_dtype(s):
                t = pd.to_datetime(s, unit="ms", utc=True, errors="coerce")
            else:
                t = pd.to_datetime(s, utc=True, errors="coerce")
            if t.notna().mean() > 0.9:
                return t
    if "year" in df.columns and "month" in df.columns:
        return pd.to_datetime(dict(year=df["year"], month=df["month"], day=1), utc=True, errors="coerce")
    raise ValueError("Could not find a parsable 'date', 'time', or ('year', 'month') column.")


def load_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=RENAMES)
    missing = [c for c in RAW_COLS + ["tsunami"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}. Found: {list(df.columns)}")
    n_raw = len(df)
    df = df.drop_duplicates()                                     # exact duplicate rows (as in the notebook)
    if "data_type" in df.columns:                                 # drop quarry blasts, explosions, ...
        df = df[df["data_type"].astype(str).str.strip().str.lower() == "earthquake"]
    df = df[df["magnitude"].between(-2.0, 10.0)]                  # also removes the -9.99 sentinel
    df = df.dropna(subset=RAW_COLS + ["tsunami"]).copy()
    df["tsunami"] = df["tsunami"].astype(int)
    df["ts"] = parse_time(df)
    df = df[df["ts"].notna()]
    print(f"  {path}: {n_raw:,} raw -> {len(df):,} clean | tsunami=1: {int(df['tsunami'].sum()):,}")
    return df


def load_full_catalog(csv_path: str, post_path: str | None) -> pd.DataFrame:
    keep = RAW_COLS + ["tsunami", "ts"]
    main = load_clean(csv_path)
    if len(main) != EXPECTED_CLEAN_ROWS:
        print(f"  NOTE: notebook reported {EXPECTED_CLEAN_ROWS:,} clean rows, got {len(main):,}. "
              "Fine if you changed cleaning; otherwise check the CSV version.")
    frames = [main[keep]]
    if post_path and Path(post_path).exists():
        post = load_clean(post_path)
        post = post[post["ts"] > POST_CUTOFF]                      # avoid overlap with the main CSV
        frames.append(post[keep])
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["ts"] + RAW_COLS)
    print(f"  combined: {len(df):,} rows | tsunami=1: {int(df['tsunami'].sum()):,} "
          f"({df['tsunami'].mean():.4%})")
    return df


# ------------------------------------------------------------------------------ evaluation
def metrics(y, p) -> dict:
    prev = float(np.mean(y))
    brier = brier_score_loss(y, p)
    ref = prev * (1 - prev)                                         # Brier of "always predict the base rate"
    return {"AUC-ROC": roc_auc_score(y, p), "AUC-PR": average_precision_score(y, p),
            "Brier": brier, "Brier skill vs base rate": 1 - brier / ref}


def band_report(y, p, mag) -> pd.DataFrame:
    """Mean predicted vs observed rate per magnitude band - the direct test of 'over-predicts on small/medium quakes'."""
    bands = pd.cut(mag, [-np.inf, 2.5, 4.0, 5.5, 7.0, np.inf],
                   labels=["<2.5", "2.5-4.0", "4.0-5.5", "5.5-7.0", ">=7.0"], right=False)
    d = pd.DataFrame({"y": y, "p": p, "band": bands})
    g = d.groupby("band", observed=True).agg(n=("y", "size"), positives=("y", "sum"),
                                              mean_pred=("p", "mean"), observed=("y", "mean"))
    return g


def reliability_table(y, p) -> pd.DataFrame:
    edges = [0, 0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0001]
    d = pd.DataFrame({"y": y, "p": p, "bin": pd.cut(p, edges, right=False)})
    return d.groupby("bin", observed=True).agg(n=("y", "size"), mean_pred=("p", "mean"),
                                               observed=("y", "mean"))


def sanity_check(model, tree) -> list[dict]:
    ev = pd.DataFrame(SANITY_EVENTS, columns=["name", "magnitude", "depth", "latitude", "longitude", "exp"])
    # self_tol_km: these are known catalog events that may sit in the training tree; ignore the event itself.
    p = predict_tsunami_probability(model, tree, ev, self_tol_km=1.0)
    rows = []
    for (_, r), prob in zip(ev.iterrows(), p):
        lo, hi = r["exp"]
        rows.append({"event": r["name"], "prob": float(prob), "expected": f"{lo:.2f}-{hi:.2f}",
                     "status": "PASS" if lo <= prob <= hi else "WARN"})
    return rows


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="Eartquakes-1990-2023.csv")
    ap.add_argument("--post", default="data_processed/post_2023_events.csv")
    ap.add_argument("--out-dir", default="data_processed")
    ap.add_argument("--split", choices=["stratified", "temporal"], default="stratified")
    ap.add_argument("--no-ipw", action="store_true", help="ablation: no inverse-sampling weights (nothing saved)")
    args = ap.parse_args()
    pd.set_option("display.width", 160, "display.float_format", lambda v: f"{v:.5f}")

    print("[1/5] Loading + cleaning")
    df_all = load_full_catalog(args.csv, args.post)
    era_cut = pd.Timestamp(LABEL_ERA_START, tz="UTC")
    df = df_all[df_all["ts"] >= era_cut].copy().reset_index(drop=True)
    n_pre = len(df_all) - len(df)
    print(f"  labeled-era filter (ts >= {LABEL_ERA_START}): dropped {n_pre:,} pre-2013 rows "
          f"(0 USGS tsunami flags) -> {len(df):,} rows | tsunami=1: {int(df['tsunami'].sum()):,} "
          f"({df['tsunami'].mean():.4%})")

    print(f"\n[2/5] Split ({args.split}) BEFORE any sampling or feature computation")
    if args.split == "stratified":
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["tsunami"], random_state=SEED)
    else:
        yr = df["ts"].dt.year
        train_df, test_df = df[yr <= 2021], df[yr >= 2022]
    print(f"  train {len(train_df):,} ({int(train_df['tsunami'].sum())} pos) | "
          f"test {len(test_df):,} ({int(test_df['tsunami'].sum())} pos, prevalence {test_df['tsunami'].mean():.4%})")

    print("\n[3/5] Hard-negative sampling on TRAIN negatives only")
    train_bal = hard_negative_sample(train_df).rename(columns={"tsunami": "label"})
    neg = train_bal[train_bal["label"] == 0]
    for lo, hi, n in NEG_STRATA:
        b = neg[(neg["magnitude"] >= lo) & (neg["magnitude"] < hi)]
        if len(b):
            print(f"  negatives M[{lo},{hi}): kept {len(b):>6,}  weight {b['sample_weight'].iloc[0]:>9.2f}")
    print(f"  positives kept: {int((train_bal['label'] == 1).sum()):,}")

    print("\n[4/5] Features, fit, calibrate, evaluate on the untouched test set")
    tree, X_tr, y_tr, w_tr = prepare_training_matrix(train_bal, use_weights=not args.no_ipw)
    X_te = engineer_features(test_df, tree)                        # tree = TRAIN positives only
    y_te = test_df["tsunami"].to_numpy(dtype=int)
    results, fitted = {}, {}
    for name in make_candidates():
        m = fit_model(name, X_tr, y_tr, w_tr)
        p = m.predict_proba(X_te[FEATURES])[:, 1]
        results[name], fitted[name] = metrics(y_te, p), (m, p)
    res_df = pd.DataFrame(results).T
    print(res_df.to_string())
    winner = res_df.sort_values(["AUC-PR", "Brier"], ascending=[False, True]).index[0]
    print(f"\n  Winner (highest AUC-PR, tie -> lowest Brier): {winner}")
    model, p_win = fitted[winner]

    print("\n  Calibration by magnitude band (mean_pred should ~= observed):")
    print(band_report(y_te, p_win, test_df["magnitude"].to_numpy()).to_string())
    print("\n  Reliability (all test rows):")
    print(reliability_table(y_te, p_win).to_string())

    print("\n[5/5] Sanity checks on known events")
    sanity = sanity_check(model, tree)
    print(pd.DataFrame(sanity).to_string(index=False))

    if args.no_ipw:
        print("\n--no-ipw is an ablation: nothing saved.")
        return
    if args.split == "temporal":
        print("\n--split temporal is a robustness check: nothing saved (train the production model with the default split).")
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_bal[RAW_COLS + ["label", "sample_weight"]].to_parquet(out / "sim_train_bal.parquet", index=False)
    card = {"winner": winner, "target": "USGS tsunami information statement issued (tsunami==1)",
            "label_era_start": LABEL_ERA_START,
            "features": FEATURES, "split": args.split,
            "n_train_rows_after_sampling": int(len(train_bal)), "n_test_rows": int(len(test_df)),
            "n_test_positives": int(y_te.sum()),
            "metrics": {k: {m: float(v) for m, v in r.items()} for k, r in results.items()},
            "sanity_checks": sanity}
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    print(f"\nSaved {out/'sim_train_bal.parquet'} and {out/'model_card.json'}")


if __name__ == "__main__":
    main()
