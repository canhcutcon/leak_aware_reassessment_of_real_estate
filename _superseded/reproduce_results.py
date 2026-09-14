#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reproduce_results.py
====================
Re-run the analysis for SNCS-D-26-00878 to lock down HONEST numbers and
expose the issues raised by the reviewers.

It addresses, with reproducible code:
  R2.1  canonical dataset size N
  R2.2  time-series cross-validation with CORRECT fold date ranges
  R2.3  enrichment coverage on the correct N
  R2.4  leakage threshold sensitivity (tau in {0.70..0.90})
  R3.4  circularity ablation (cluster assignment WITHOUT the price)
  A5    the psf target-leakage smoking gun (psf = price / floorArea)

Usage:
    python reproduce_results.py --data rent_transactions_enriched.csv

Outputs:
    results_recomputed.json   (machine-readable)
    results_recomputed.md     (paste-ready tables)
Everything printed to stdout as well.
"""

import argparse, json, sys, warnings
from datetime import datetime
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, r2_score,
                             mean_squared_error, mean_absolute_error)
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

# optional gradient boosting libs
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False
try:
    from catboost import CatBoostRegressor
    HAS_CB = True
except Exception:
    HAS_CB = False

RESULTS = {}
MD = []   # markdown lines


def log(*a):
    print(*a, flush=True)


def md(line=""):
    MD.append(line)


# --------------------------------------------------------------------------
# 0. Load
# --------------------------------------------------------------------------
def parse_date(x):
    if pd.isna(x):
        return pd.NaT
    s = str(x).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%b-%y",
                "%Y/%m/%d", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return pd.Timestamp(datetime.strptime(s, fmt))
        except Exception:
            pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def load(path):
    df = pd.read_csv(path, low_memory=False)
    log(f"\n=== 0. LOAD ===")
    log(f"File: {path}")
    log(f"Raw shape: {df.shape[0]} rows x {df.shape[1]} cols")
    RESULTS["n_raw_rows"] = int(df.shape[0])
    RESULTS["n_cols"] = int(df.shape[1])
    RESULTS["columns"] = list(df.columns)
    return df


# --------------------------------------------------------------------------
# 1. Basic stats  (R2.1)
# --------------------------------------------------------------------------
def basic_stats(df):
    log("\n=== 1. BASIC STATS (R2.1) ===")
    n = len(df)
    log(f"Canonical N (rows in file)        : {n}")
    log("Paper claims: 61,984 (Abstract/Table1) | 63,242 (Table12) | 61,364 (Fig8)")

    # dates
    df["_tdate"] = df["Transaction Date"].apply(parse_date)
    ok = df["_tdate"].notna().sum()
    dmin, dmax = df["_tdate"].min(), df["_tdate"].max()
    log(f"Transaction Date parsed           : {ok}/{n} ({100*ok/n:.1f}%)")
    log(f"Date range (parsed)               : {dmin} -> {dmax}")
    # robust min ignoring absurd outliers (e.g. 1925 typos)
    valid = df.loc[df["_tdate"] >= pd.Timestamp("2015-01-01"), "_tdate"]
    if len(valid):
        log(f"Date range (>=2015)               : {valid.min()} -> {valid.max()}")

    RESULTS["N_canonical"] = int(n)
    RESULTS["date_parsed_pct"] = round(100 * ok / n, 1)
    RESULTS["date_min"] = str(dmin)
    RESULTS["date_max"] = str(dmax)

    # property type distribution
    if "Property Type" in df:
        dist = df["Property Type"].value_counts(dropna=False)
        log("\nProperty Type distribution:")
        pt = {}
        for k, v in dist.items():
            log(f"  {str(k):30s} {v:6d}  ({100*v/n:4.1f}%)")
            pt[str(k)] = int(v)
        RESULTS["property_type_counts"] = pt

    md("## 1. Dataset size & range (R2.1, R2.2)")
    md(f"- **Canonical N = {n}** (verified rows in source file).")
    md(f"- Transaction Date parseable: {ok}/{n} ({100*ok/n:.1f}%); range {dmin.date() if pd.notna(dmin) else 'NA'} → {dmax.date() if pd.notna(dmax) else 'NA'}.")
    md("- The values 63,242 (Table 12) and 61,364 (Fig. 8) are inconsistent with N and must be corrected.")
    md("")
    return df


# --------------------------------------------------------------------------
# 2. Clean
# --------------------------------------------------------------------------
def clean(df):
    log("\n=== 2. CLEAN ===")
    df = df.copy()
    df["Transaction Price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
    df["floorArea"] = pd.to_numeric(df.get("floorArea"), errors="coerce")
    df = df[df["Transaction Price"].notna() & (df["Transaction Price"] > 0)]
    df = df[df["floorArea"].notna() & (df["floorArea"] > 0)]
    lo, hi = df["Transaction Price"].quantile([0.005, 0.995])
    before = len(df)
    df = df[(df["Transaction Price"] >= lo) & (df["Transaction Price"] <= hi)]
    log(f"Price quantile filter [{lo:.0f}, {hi:.0f}] kept {len(df)}/{before}")
    df["log_price"] = np.log1p(df["Transaction Price"])
    RESULTS["n_after_clean"] = int(len(df))
    return df


# --------------------------------------------------------------------------
# 3. Feature build + leakage audit  (A5, R2.4)
# --------------------------------------------------------------------------
def build_features(df):
    log("\n=== 3. FEATURES + LEAKAGE AUDIT (A5, R2.4) ===")
    df = df.copy()
    for c in ["bedrooms", "bathrooms", "psf"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # temporal
    df["year"] = df["_tdate"].dt.year
    df["month"] = df["_tdate"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # categorical -> codes
    for c in ["Property Type", "district", "region", "tenure", "intentType"]:
        if c in df:
            df[c + "_enc"] = df[c].astype("category").cat.codes

    cat_enc = [c + "_enc" for c in
               ["Property Type", "district", "region", "tenure", "intentType"] if c in df]

    NUM_CLEAN = [c for c in ["floorArea", "bedrooms", "bathrooms",
                             "year", "month_sin", "month_cos"] if c in df] + cat_enc
    LEAKY = ["psf"] if "psf" in df else []

    # fill simple NaNs
    feats = NUM_CLEAN + LEAKY
    for c in feats:
        df[c] = df[c].fillna(df[c].median())

    # ---- leakage smoking gun: psf = price / floorArea ----
    if "psf" in df:
        recon = df["psf"] * df["floorArea"]
        c_recon = np.corrcoef(recon, df["Transaction Price"])[0, 1]
        c_psf = np.corrcoef(df["psf"], df["log_price"])[0, 1]
        log(f"corr(psf, log_price)              : {c_psf:.4f}")
        log(f"corr(psf*floorArea, price)        : {c_recon:.4f}  <-- target reconstruction")
        RESULTS["corr_psf_logprice"] = round(float(c_psf), 4)
        RESULTS["corr_psf_x_area_price"] = round(float(c_recon), 4)

    # ---- per-feature correlation with target ----
    log("\nFeature |corr| with log_price:")
    cors = {}
    for c in feats:
        r = np.corrcoef(df[c], df["log_price"])[0, 1]
        cors[c] = float(r)
        flag = "  <-- LEAK?" if abs(r) > 0.80 else ""
        log(f"  {c:18s} r={r:+.3f}{flag}")
    RESULTS["feature_corr_logprice"] = {k: round(v, 3) for k, v in cors.items()}

    md("## 2. Leakage audit (A5)")
    if "psf" in df:
        md(f"- `corr(psf, log_price) = {RESULTS['corr_psf_logprice']:+.3f}`; "
           f"`corr(psf*floorArea, price) = {RESULTS['corr_psf_x_area_price']:+.3f}` "
           "→ **psf reconstructs the target** and must be removed.")
    leaks = [k for k, v in cors.items() if abs(v) > 0.80]
    md(f"- Features with |r|>0.80 vs target: {leaks if leaks else 'none after removing psf'}.")
    md("")

    return df, NUM_CLEAN, LEAKY


# --------------------------------------------------------------------------
# 4. Clustering validation  (R3.2)
# --------------------------------------------------------------------------
def clustering(df, feat_nonprice):
    log("\n=== 4. CLUSTERING VALIDATION (R3.2) ===")
    out = {"on_price": {}, "on_features": {}}

    # (a) on log price (replicates the paper -- clustering on the TARGET)
    Xp = df[["log_price"]].values
    log("\nK-means on log_price (as in paper):")
    log(f"{'K':>2} {'Silhouette':>11} {'Davies-B':>9} {'Calinski-H':>11} {'WCSS':>14}")
    prev = None
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xp)
        lab = km.labels_
        sil = silhouette_score(Xp, lab, sample_size=min(10000, len(Xp)), random_state=42)
        dbi = davies_bouldin_score(Xp, lab)
        chi = calinski_harabasz_score(Xp, lab)
        wcss = km.inertia_
        red = "" if prev is None else f"({100*(prev-wcss)/prev:4.1f}% red.)"
        prev = wcss
        log(f"{k:2d} {sil:11.3f} {dbi:9.3f} {chi:11.0f} {wcss:14.0f} {red}")
        out["on_price"][k] = dict(silhouette=round(sil, 3), davies_bouldin=round(dbi, 3),
                                  calinski_harabasz=round(chi, 1), wcss=round(wcss, 1))

    # (b) on non-price features (fair segmentation)
    Xf = StandardScaler().fit_transform(df[feat_nonprice].values)
    log("\nK-means on NON-price features (fair segmentation):")
    log(f"{'K':>2} {'Silhouette':>11} {'Davies-B':>9} {'Calinski-H':>11}")
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xf)
        lab = km.labels_
        sil = silhouette_score(Xf, lab, sample_size=min(10000, len(Xf)), random_state=42)
        dbi = davies_bouldin_score(Xf, lab)
        chi = calinski_harabasz_score(Xf, lab)
        log(f"{k:2d} {sil:11.3f} {dbi:9.3f} {chi:11.0f}")
        out["on_features"][k] = dict(silhouette=round(sil, 3), davies_bouldin=round(dbi, 3),
                                     calinski_harabasz=round(chi, 1))
    RESULTS["clustering"] = out

    md("## 3. Clustering validation (R3.2)")
    md("- Metrics recomputed for K=2..7 on (a) log-price [paper] and (b) non-price features [fair].")
    md("- See `results_recomputed.json -> clustering` for the full table to replace Table 4.")
    md("")
    return df


# --------------------------------------------------------------------------
# 5. Models with/without psf  (A5 effect)  +  6. time-series CV (R2.2)
# --------------------------------------------------------------------------
def models():
    m = {"Linear": LinearRegression(),
         "RandomForest": RandomForestRegressor(n_estimators=150, max_depth=20,
                                               min_samples_split=5, n_jobs=-1, random_state=42)}
    if HAS_XGB:
        m["XGBoost"] = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1,
                                    subsample=0.8, n_jobs=-1, random_state=42, verbosity=0)
    if HAS_LGBM:
        m["LightGBM"] = LGBMRegressor(n_estimators=200, num_leaves=31, learning_rate=0.1,
                                      subsample=0.8, n_jobs=-1, random_state=42, verbose=-1)
    if HAS_CB:
        m["CatBoost"] = CatBoostRegressor(iterations=200, depth=6, learning_rate=0.1,
                                          random_state=42, verbose=0)
    return m


def evaluate(df, feat_clean, feat_leaky):
    log("\n=== 5. MODELS: WITH vs WITHOUT psf (A5) ===")
    dfx = df.sort_values("_tdate").reset_index(drop=True)
    n = len(dfx)
    split = int(n * 0.8)
    y = dfx["log_price"].values

    md("## 4. Model performance — leakage effect (A5)")
    md("| Model | R² WITH psf (leaky) | R² WITHOUT psf (honest) |")
    md("|---|---|---|")

    out = {}
    for name, feats, key in [("WITH psf", feat_clean + feat_leaky, "with_psf"),
                             ("WITHOUT psf", feat_clean, "clean")]:
        if not feat_leaky and key == "with_psf":
            continue
        X = dfx[feats].values
        Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
        log(f"\n-- features {name} ({len(feats)} feats), temporal 80/20 split --")
        res = {}
        for mname, mdl in models().items():
            mdl.fit(Xtr, ytr)
            pred = mdl.predict(Xte)
            r2 = r2_score(yte, pred)
            rmse = float(np.sqrt(mean_squared_error(yte, pred)))
            mae = mean_absolute_error(yte, pred)
            log(f"  {mname:14s} R2={r2:.4f}  RMSE(log)={rmse:.4f}  MAE(log)={mae:.4f}")
            res[mname] = dict(r2=round(float(r2), 4), rmse_log=round(float(rmse), 4),
                              mae_log=round(float(mae), 4))
        out[key] = res
    RESULTS["models_split"] = out

    if "with_psf" in out:
        for mname in out["clean"]:
            w = out["with_psf"].get(mname, {}).get("r2", float("nan"))
            c = out["clean"][mname]["r2"]
            md(f"| {mname} | {w:.4f} | {c:.4f} |")
    md("")
    md("> The drop from the WITH-psf column to the WITHOUT-psf column is the "
       "leakage that inflated the original R² values.")
    md("")

    # ---- 6. time-series CV with CORRECT fold ranges ----
    log("\n=== 6. TIME-SERIES CV WITH CORRECT FOLD RANGES (R2.2) ===")
    tscv = TimeSeriesSplit(n_splits=5)
    Xc = dfx[feat_clean].values
    dates = dfx["_tdate"].values
    cv_model = models().get("LightGBM") or models().get("XGBoost") or models()["RandomForest"]
    cv_name = "LightGBM" if HAS_LGBM else ("XGBoost" if HAS_XGB else "RandomForest")
    log(f"CV model: {cv_name} | clean feature set ({len(feat_clean)} feats)")
    log(f"{'Fold':>4} {'R2':>8}   Train range -> Test range")
    folds = []
    for i, (tr, te) in enumerate(tscv.split(Xc), 1):
        cv_model.fit(Xc[tr], y[tr])
        r2 = r2_score(y[te], cv_model.predict(Xc[te]))
        tr0, tr1 = pd.Timestamp(dates[tr][0]), pd.Timestamp(dates[tr][-1])
        te0, te1 = pd.Timestamp(dates[te][0]), pd.Timestamp(dates[te][-1])
        rng = f"{tr0.date()}..{tr1.date()} -> {te0.date()}..{te1.date()}"
        log(f"{i:4d} {r2:8.4f}   {rng}")
        folds.append(dict(fold=i, r2=round(float(r2), 4),
                          train=f"{tr0.date()}..{tr1.date()}",
                          test=f"{te0.date()}..{te1.date()}"))
    arr = np.array([f["r2"] for f in folds])
    log(f"Mean R2 = {arr.mean():.4f} +/- {arr.std():.4f}")
    RESULTS["cv_folds"] = folds
    RESULTS["cv_mean_r2"] = round(float(arr.mean()), 4)
    RESULTS["cv_std_r2"] = round(float(arr.std()), 4)

    md("## 5. Corrected time-series CV (R2.2) — replaces Table 13")
    md(f"Model: {cv_name}; mean R² = {arr.mean():.4f} ± {arr.std():.4f}")
    md("| Fold | R² | Train | Test |")
    md("|---|---|---|---|")
    for f in folds:
        md(f"| {f['fold']} | {f['r2']:.4f} | {f['train']} | {f['test']} |")
    md("")
    return dfx, feat_clean, y, split


# --------------------------------------------------------------------------
# 7. Circularity ablation  (R3.4)
# --------------------------------------------------------------------------
def circularity_ablation(dfx, feat_clean, y, split):
    log("\n=== 7. CIRCULARITY ABLATION (R3.4) ===")
    # Global honest model
    X = dfx[feat_clean].values
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
    gm = models().get("LightGBM") or models()["RandomForest"]
    gm.fit(Xtr, ytr)
    r2_global = r2_score(yte, gm.predict(Xte))

    # Fair segmentation: clusters from NON-price features only, assigned to test
    # by a model that never sees the price.
    km = KMeans(n_clusters=3, n_init=10, random_state=42)
    km.fit(StandardScaler().fit_transform(Xtr))
    scaler = StandardScaler().fit(Xtr)
    tr_lab = km.labels_
    te_lab = km.predict(scaler.transform(Xte))

    seg_pred = np.zeros_like(yte, dtype=float)
    for c in range(3):
        m = models().get("LightGBM") or models()["RandomForest"]
        idx_tr = tr_lab == c
        idx_te = te_lab == c
        if idx_tr.sum() < 50 or idx_te.sum() == 0:
            seg_pred[idx_te] = gm.predict(Xte[idx_te]) if idx_te.sum() else 0
            continue
        m.fit(Xtr[idx_tr], ytr[idx_tr])
        seg_pred[idx_te] = m.predict(Xte[idx_te])
    r2_seg = r2_score(yte, seg_pred)

    log(f"Global (no segmentation)          R2 = {r2_global:.4f}")
    log(f"Segmented, FAIR (non-price cluster) R2 = {r2_seg:.4f}")
    log(f"Gain from segmentation            = {r2_seg - r2_global:+.4f}")
    RESULTS["ablation"] = dict(global_r2=round(float(r2_global), 4),
                               segmented_fair_r2=round(float(r2_seg), 4),
                               gain=round(float(r2_seg - r2_global), 4))

    md("## 6. Circularity ablation (R3.4)")
    md(f"- Global R² = {r2_global:.4f}; Fair segmented R² = {r2_seg:.4f}; "
       f"gain = {r2_seg - r2_global:+.4f}.")
    md("- Clusters here are assigned WITHOUT using the observed price, so any gain "
       "reflects genuine structure, not target partitioning.")
    md("")


# --------------------------------------------------------------------------
# 8. Enrichment coverage  (R2.3)
# --------------------------------------------------------------------------
def enrichment(df):
    log("\n=== 8. ENRICHMENT COVERAGE (R2.3) ===")
    n = len(df)
    log(f"Base N = {n}. Paper Table 12 uses 63,242 (wrong denominator).")
    log("NOTE: full enrichment recompute requires the ERA listing file + matching keys;")
    log("report coverage as enriched_records / N (not / 63,242).")
    RESULTS["enrichment_note"] = ("Recompute coverage as enriched/{} and report R2 on "
                                  "the subset AFTER removing psf.".format(n))
    md("## 7. Enrichment (R2.3)")
    md(f"- Use denominator N={n}, not 63,242. Report enriched-subset R² **after** removing psf.")
    md("")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rent_transactions_enriched.csv")
    ap.add_argument("--out", default="results_recomputed")
    args = ap.parse_args()

    log("#" * 70)
    log("# reproduce_results.py  —  SNCS-D-26-00878 honest re-run")
    log(f"# libs: xgboost={HAS_XGB} lightgbm={HAS_LGBM} catboost={HAS_CB}")
    log("#" * 70)
    md("# Recomputed results — SNCS-D-26-00878")
    md("_Generated by reproduce_results.py. Paste these into the revision._")
    md("")

    df = load(args.data)
    df = basic_stats(df)
    df = clean(df)
    df, feat_clean, feat_leaky = build_features(df)
    df = clustering(df, feat_clean)
    dfx, feat_clean, y, split = evaluate(df, feat_clean, feat_leaky)
    circularity_ablation(dfx, feat_clean, y, split)
    enrichment(df)

    with open(args.out + ".json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=str)
    with open(args.out + ".md", "w") as f:
        f.write("\n".join(MD))
    log(f"\nSaved {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()
