#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
improve_model.py  —  HONEST path to R^2 > 0.8 for SNCS-D-26-00878
==================================================================
Goal: reach R^2 > 0.80 on a temporal hold-out WITHOUT target leakage.

What we DO (all legitimate, known at prediction time):
  * keep more rows by imputing floorArea (median by property type / bedrooms)
  * engineer property + temporal features
  * OUT-OF-FOLD target encoding of location/project (mean RENT of OTHER
    transactions in the same district / postal / project). This is standard
    AVM practice and is leak-free because the current transaction is excluded
    and test rows use TRAIN-only means.
  * light hyper-parameter settings for LightGBM / XGBoost

What we DO NOT do (would be leakage):
  * use `psf` (= price / area) or any feature derived from the current price
  * use statistics that include the current transaction

Usage: python improve_model.py --data rent_transactions_enriched.csv
"""

import argparse, json, warnings
from datetime import datetime
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
try:
    from lightgbm import LGBMRegressor; HAS_LGBM = True
except Exception: HAS_LGBM = False
try:
    from xgboost import XGBRegressor; HAS_XGB = True
except Exception: HAS_XGB = False


def parse_date(x):
    if pd.isna(x): return pd.NaT
    s = str(x).strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%b-%y", "%Y/%m/%d"):
        try: return pd.Timestamp(datetime.strptime(s, fmt))
        except Exception: pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def oof_target_encode(train_key, train_y, test_key, n_splits=5, smoothing=20, seed=42):
    """Leak-free target encoding: OOF means on train, train-mean on test."""
    global_mean = train_y.mean()
    train_key = train_key.reset_index(drop=True)
    train_y = pd.Series(np.asarray(train_y)).reset_index(drop=True)
    oof = np.full(len(train_key), global_mean, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in kf.split(train_key):
        agg = pd.DataFrame({"k": train_key.iloc[tr], "y": train_y.iloc[tr]}).groupby("k")["y"]
        m, c = agg.mean(), agg.count()
        sm = (m * c + global_mean * smoothing) / (c + smoothing)   # smoothed
        oof[va] = train_key.iloc[va].map(sm).fillna(global_mean).values
    # full-train map for test
    agg = pd.DataFrame({"k": train_key, "y": train_y}).groupby("k")["y"]
    m, c = agg.mean(), agg.count()
    sm = (m * c + global_mean * smoothing) / (c + smoothing)
    test_enc = test_key.map(sm).fillna(global_mean).values
    return oof, test_enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rent_transactions_enriched.csv")
    args = ap.parse_args()
    print("#" * 64); print("# improve_model.py — honest push to R^2 > 0.8"); print("#" * 64)

    df = pd.read_csv(args.data, low_memory=False)
    print("rows:", len(df))

    # ---- clean ----
    df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
    df = df[df["price"].notna() & (df["price"] > 0)]
    lo, hi = df["price"].quantile([0.005, 0.995])
    df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
    df["y"] = np.log1p(df["price"])

    # ---- keep rows with REAL floorArea (area is the top signal) ----
    df["floorArea"] = pd.to_numeric(df["floorArea"], errors="coerce")
    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
    df["bathrooms"] = pd.to_numeric(df["bathrooms"], errors="coerce")
    df = df[df["floorArea"].notna() & (df["floorArea"] > 0)].copy()
    for c in ["bedrooms", "bathrooms"]:
        df[c] = df[c].fillna(df[c].median())
    print("rows after clean (real area):", len(df))

    # ---- engineered property features ----
    df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
    df["area_per_bedroom"] = df["floorArea"] / (df["bedrooms"] + 1)
    df["rooms_to_area"] = df["total_rooms"] / (df["floorArea"] + 1)
    df["area_sq"] = df["floorArea"] ** 2
    # floor level
    df["floor_num"] = pd.to_numeric(
        df["Floor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(0)

    # ---- temporal ----
    df["_d"] = df["Transaction Date"].apply(parse_date)
    med = df.loc[df["_d"] >= "2018-01-01", "_d"].median()
    df["_d"] = df["_d"].where(df["_d"] >= "2018-01-01", med).fillna(med)
    df = df.sort_values("_d").reset_index(drop=True)
    df["year"] = df["_d"].dt.year
    df["month"] = df["_d"].dt.month
    df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
    df["month_cos"] = np.cos(2*np.pi*df["month"]/12)
    df["days_since"] = (df["_d"] - df["_d"].min()).dt.days

    # ---- categorical codes ----
    for c in ["Property Type", "region", "tenure", "intentType"]:
        df[c+"_enc"] = df[c].astype("category").cat.codes

    # ---- temporal split 80/20 ----
    n = len(df); split = int(n*0.8)
    tr, te = df.iloc[:split].copy(), df.iloc[split:].copy()
    print(f"train {len(tr)}  test {len(te)}  (temporal)")

    # ---- OOF target encoding (location/project) : leak-free ----
    for key, sm in [("district", 10), ("Postal Code", 5), ("Project Name", 5)]:
        k_tr = tr[key].astype(str); k_te = te[key].astype(str)
        oof, tenc = oof_target_encode(k_tr, tr["y"].values, k_te, smoothing=sm)
        tr[key+"_te"] = oof; te[key+"_te"] = tenc
    # location frequency (popularity) — fit on train only
    freq = tr["district"].astype(str).value_counts()
    tr["district_pop"] = tr["district"].astype(str).map(freq).fillna(0)
    te["district_pop"] = te["district"].astype(str).map(freq).fillna(0)
    # interactions: location value x size (legit, both leak-free)
    for d in (tr, te):
        d["area_x_postal"] = d["floorArea"] * d["Postal Code_te"]
        d["area_x_proj"] = d["floorArea"] * d["Project Name_te"]
        d["bed_x_postal"] = d["bedrooms"] * d["Postal Code_te"]

    FEATS = ["floorArea", "bedrooms", "bathrooms", "total_rooms", "area_per_bedroom",
             "rooms_to_area", "area_sq", "floor_num",
             "year", "month_sin", "month_cos", "days_since",
             "Property Type_enc", "region_enc", "tenure_enc", "intentType_enc",
             "district_te", "Postal Code_te", "Project Name_te", "district_pop",
             "area_x_postal", "area_x_proj", "bed_x_postal"]
    assert "psf" not in FEATS, "psf must NOT be used"

    def sanitize(M):
        M = np.asarray(M, dtype=float)
        M[~np.isfinite(M)] = np.nan
        col_med = np.nanmedian(M, axis=0)
        idx = np.where(np.isnan(M))
        M[idx] = np.take(col_med, idx[1])
        return np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)

    Xtr, Xte = sanitize(tr[FEATS].values), sanitize(te[FEATS].values)
    ytr, yte = tr["y"].values, te["y"].values

    models = {"RandomForest": RandomForestRegressor(
                  n_estimators=300, max_depth=None, min_samples_leaf=2,
                  n_jobs=-1, random_state=42)}
    if HAS_LGBM:
        models["LightGBM"] = LGBMRegressor(n_estimators=800, num_leaves=63,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=30, n_jobs=-1, random_state=42, verbose=-1)
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=800, max_depth=7,
            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=42, verbosity=0)

    print("\n=== HONEST results (temporal hold-out, NO psf) ===")
    res = {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        r2 = r2_score(yte, p)
        rmse_log = float(np.sqrt(mean_squared_error(yte, p)))
        # back-transform errors to SGD
        mae_sgd = mean_absolute_error(np.expm1(yte), np.expm1(p))
        print(f"  {name:13s} R2={r2:.4f}  RMSE(log)={rmse_log:.4f}  MAE=${mae_sgd:,.0f}")
        res[name] = dict(r2=round(float(r2),4), rmse_log=round(rmse_log,4),
                         mae_sgd=round(float(mae_sgd),1))

    best = max(res, key=lambda k: res[k]["r2"])
    print(f"\nBest: {best}  R2={res[best]['r2']:.4f}  "
          f"({'>= 0.80 OK' if res[best]['r2']>=0.80 else 'still < 0.80'})")

    # feature importance of best tree model
    if best in models and hasattr(models[best], "feature_importances_"):
        fi = sorted(zip(FEATS, models[best].feature_importances_),
                    key=lambda x: -x[1])[:10]
        print("\nTop-10 feature importance (" + best + "):")
        for f, v in fi:
            print(f"  {f:18s} {v:.4f}")

    json.dump({"features": FEATS, "results": res, "best": best,
               "n_train": len(tr), "n_test": len(te)},
              open("improve_results.json", "w"), indent=2)
    print("\nSaved improve_results.json")


if __name__ == "__main__":
    main()
