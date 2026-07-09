"""A5 — Can the leaky setup reach R^2 ~ 0.99 (tab:initial_results)?

Rebuilds the honest feature set (same as revision_pipeline.py) PLUS the four
price-derived leaky candidates (psf, proj_avg_incl, mth_med_incl,
price_pct_in_mth), then trains RF / XGB / LGBM / CatBoost under
(a) random 80/20 split and (b) temporal 80/20 split.

If neither setup approaches 0.99, tab:initial_results must be replaced with the
reproducible leaky-vs-honest pair and the "R^2 > 0.99" prose corrected.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

SEED = 42
rng = np.random.RandomState(SEED)

def parse_date(x):
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return pd.NaT
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
df["_d"] = df["Transaction Date"].apply(parse_date)
df.loc[df["_d"] < "2018-01-01", "_d"] = pd.NaT
df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
df = df[df["price"] > 0].copy()
lo, hi = df["price"].quantile([0.005, 0.995])
df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
df["y"] = np.log1p(df["price"])
df["psf_raw"] = pd.to_numeric(df["psf"], errors="coerce")
for c in ["floorArea", "bedrooms", "bathrooms"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# honest engineered features (mirrors revision_pipeline.build)
df["floorArea"] = df.groupby(["Property Type", "bedrooms"])["floorArea"].transform(
    lambda s: s.fillna(s.median()))
df["floorArea"] = df["floorArea"].fillna(df["floorArea"].median())
for c in ["bedrooms", "bathrooms"]:
    df[c] = df[c].fillna(df[c].median())
df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
df["area_per_bed"] = df["floorArea"] / (df["bedrooms"] + 1)
df["rooms_to_area"] = df["total_rooms"] / (df["floorArea"] + 1)
df["area_sq"] = df["floorArea"] ** 2
df["floor_num"] = pd.to_numeric(df["Floor"].astype(str).str.extract(r"(\d+)")[0],
                                errors="coerce").fillna(0)
dd = df["_d"].fillna(df["_d"].median())
df["year"] = dd.dt.year; df["month"] = dd.dt.month
df["msin"] = np.sin(2 * np.pi * df["month"] / 12)
df["mcos"] = np.cos(2 * np.pi * df["month"] / 12)
df["days"] = (dd - dd.min()).dt.days
for c in ["Property Type", "region", "tenure", "intentType", "district",
          "Postal Code", "Project Name"]:
    df[c + "_e"] = df[c].astype("category").cat.codes

# leaky features (include current transaction — as the original pipeline did)
df["psf_leak"] = df["psf_raw"].fillna(df["psf_raw"].median())
df["proj_avg_incl"] = df.groupby("Project Name")["price"].transform("mean")
df["mth_med_incl"] = df.groupby(dd.dt.to_period("M"))["price"].transform("median")
df["price_pct_in_mth"] = df.groupby(dd.dt.to_period("M"))["price"].rank(pct=True)

HONEST = ["floorArea", "bedrooms", "bathrooms", "total_rooms", "area_per_bed",
          "rooms_to_area", "area_sq", "floor_num", "year", "msin", "mcos", "days",
          "Property Type_e", "region_e", "tenure_e", "intentType_e",
          "district_e", "Postal Code_e", "Project Name_e"]
LEAKY = ["psf_leak", "proj_avg_incl", "mth_med_incl", "price_pct_in_mth"]
FEATS = HONEST + LEAKY

def models():
    return {
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=20,
                                              min_samples_split=5, max_features="sqrt",
                                              random_state=SEED, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=500, learning_rate=0.05,
                                    max_depth=8, random_state=SEED, n_jobs=-1,
                                    verbosity=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05,
                                      random_state=SEED, n_jobs=-1, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=500, learning_rate=0.05,
                                      depth=8, random_seed=SEED, verbose=0),
    }

def run(tr, te, label):
    print(f"\n=== {label} (train {len(tr)} / test {len(te)}) ===")
    Xtr, Xte = tr[FEATS].values.astype(np.float64), te[FEATS].values.astype(np.float64)
    finite = Xtr[np.isfinite(Xtr)]
    cap = np.abs(finite).max() if finite.size else 1.0
    for M in (Xtr, Xte):
        np.nan_to_num(M, copy=False, nan=0.0, posinf=cap, neginf=-cap)
    ytr, yte = tr["y"].values, te["y"].values
    for name, m in models().items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        r2 = r2_score(yte, pred)
        rmse_log = float(np.sqrt(mean_squared_error(yte, pred)))
        y_sgd, p_sgd = np.expm1(yte), np.expm1(pred)
        rmse_sgd = float(np.sqrt(mean_squared_error(y_sgd, p_sgd)))
        mae_sgd = float(np.mean(np.abs(y_sgd - p_sgd)))
        mape = float(np.mean(np.abs((y_sgd - p_sgd) / y_sgd))) * 100
        print(f"  {name:<13} R2(log)={r2:.4f}  RMSE(log)={rmse_log:.4f}  "
              f"RMSE($)={rmse_sgd:,.0f}  MAE($)={mae_sgd:,.0f}  MAPE={mape:.2f}%")
    print("  paper tab:initial_results: RF 0.9935 / XGB 0.9951 / LGBM 0.9938 / CatBoost 0.9945")

# (a) random 80/20
idx = rng.permutation(len(df))
cut = int(0.8 * len(df))
run(df.iloc[idx[:cut]], df.iloc[idx[cut:]], "random 80/20, WITH 4 leaky features")

# (b) temporal 80/20 (dated rows only)
dm = df[df["_d"].notna()].sort_values("_d").reset_index(drop=True)
cut = int(0.8 * len(dm))
run(dm.iloc[:cut], dm.iloc[cut:], "temporal 80/20, WITH 4 leaky features")
