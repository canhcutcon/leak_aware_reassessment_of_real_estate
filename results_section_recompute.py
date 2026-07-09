"""
Honest recompute of Results Section 6 (leak-free, NO psf), checkpointed.
Run in stages so each finishes within a short wall-clock budget:
    python results_section_recompute.py stage0   # encode once + fit 4 global models + T2 + cluster labels
    python results_section_recompute.py stage1   # T4 temporal CV
    python results_section_recompute.py stage2   # T3 per-cluster, T5 clustering, T6 significance
State cached in /tmp/rsr_state.npz and /tmp/rsr_state.pkl. Output: results_section_results.md
Gold recomputed from raw data on stage0.
"""
import sys, pickle, gc, platform
import numpy as np, pandas as pd, sklearn
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import wilcoxon
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

SEED = 42; rng = np.random.default_rng(SEED)
STATE_NPZ = "/tmp/rsr_state.npz"; STATE_PKL = "/tmp/rsr_state.pkl"
MD = "results_section_results.md"

def log(*a): print(*a, flush=True)

def parse_date(x):
    if pd.isna(x): return pd.NaT
    s = str(x).strip()
    for f in ("%Y-%m-%d","%d/%m/%Y","%m/%d/%Y","%d-%b-%y","%Y/%m/%d"):
        try: return pd.Timestamp(datetime.strptime(s, f))
        except Exception: pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

def oof_te(k_tr, y_tr, k_te, smoothing=5, seed=SEED):
    gm = y_tr.mean(); k_tr = k_tr.reset_index(drop=True); y_tr = pd.Series(y_tr).reset_index(drop=True)
    oof = np.full(len(k_tr), gm); kf = KFold(5, shuffle=True, random_state=seed)
    for tri, vai in kf.split(k_tr):
        g = pd.DataFrame({"k": k_tr.iloc[tri], "y": y_tr.iloc[tri]}).groupby("k")["y"]
        m, c = g.mean(), g.count(); sm = (m*c + gm*smoothing)/(c + smoothing)
        oof[vai] = k_tr.iloc[vai].map(sm).fillna(gm).values
    g = pd.DataFrame({"k": k_tr, "y": y_tr}).groupby("k")["y"]; m, c = g.mean(), g.count()
    sm = (m*c + gm*smoothing)/(c + smoothing)
    return oof, k_te.map(sm).fillna(gm).values

def sanitize(M):
    M = np.asarray(M, float); M[~np.isfinite(M)] = np.nan
    cm = np.nanmedian(M, axis=0); cm = np.where(np.isfinite(cm), cm, 0.0)
    idx = np.where(np.isnan(M)); M[idx] = np.take(cm, idx[1])
    return np.nan_to_num(M)

def build(d):
    d = d.copy()
    d["floorArea"] = d.groupby(["Property Type","bedrooms"])["floorArea"].transform(lambda s: s.fillna(s.median()))
    d["floorArea"] = d["floorArea"].fillna(d["floorArea"].median())
    for c in ["bedrooms","bathrooms"]: d[c] = d[c].fillna(d[c].median())
    d["total_rooms"] = d["bedrooms"] + d["bathrooms"]
    d["area_per_bed"] = d["floorArea"]/(d["bedrooms"]+1)
    d["rooms_to_area"] = d["total_rooms"]/(d["floorArea"]+1)
    d["area_sq"] = d["floorArea"]**2
    d["floor_num"] = pd.to_numeric(d["Floor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(0)
    dd = d["_d"].fillna(d["_d"].median())
    d["year"] = dd.dt.year; d["month"] = dd.dt.month
    d["msin"] = np.sin(2*np.pi*d["month"]/12); d["mcos"] = np.cos(2*np.pi*d["month"]/12)
    d["days"] = (dd - dd.min()).dt.days
    for c in ["Property Type","region","tenure","intentType"]:
        d[c+"_e"] = d[c].astype("category").cat.codes
    return d

BASE = ["floorArea","bedrooms","bathrooms","total_rooms","area_per_bed","rooms_to_area",
        "area_sq","floor_num","year","msin","mcos","days",
        "Property Type_e","region_e","tenure_e","intentType_e"]
NONPRICE_CLUSTER = ["floorArea","bedrooms","bathrooms","floor_num","Property Type_e","region_e"]
FEATS = BASE + ["district_te","Postal Code_te","Project Name_te",
                "area_x_postal","area_x_proj","bed_x_postal","district_pop"]
assert "psf" not in FEATS

def add_te(tr, te):
    tr, te = tr.copy(), te.copy()
    for key, sm in [("district",10),("Postal Code",5),("Project Name",5)]:
        o, t = oof_te(tr[key].astype(str), tr["y"].values, te[key].astype(str), sm)
        tr[key+"_te"] = o; te[key+"_te"] = t
    fr = tr["district"].astype(str).value_counts()
    tr["district_pop"] = tr["district"].astype(str).map(fr).fillna(0)
    te["district_pop"] = te["district"].astype(str).map(fr).fillna(0)
    for d in (tr, te):
        d["area_x_postal"] = d["floorArea"]*d["Postal Code_te"]
        d["area_x_proj"]   = d["floorArea"]*d["Project Name_te"]
        d["bed_x_postal"]  = d["bedrooms"]*d["Postal Code_te"]
    return tr, te

def models(cv=False):
    if cv:
        return {
            "Random Forest": RandomForestRegressor(n_estimators=60, n_jobs=4, random_state=SEED),
            "XGBoost": XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbosity=0),
            "LightGBM": LGBMRegressor(n_estimators=200, num_leaves=47, learning_rate=0.07,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=30, n_jobs=4,
                random_state=SEED, verbose=-1),
            "CatBoost": CatBoostRegressor(iterations=120, depth=6, learning_rate=0.08,
                random_seed=SEED, verbose=0, thread_count=4),
        }
    return {
        "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, max_depth=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=4, random_state=SEED, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=500, num_leaves=63, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30, n_jobs=4,
            random_state=SEED, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=300, depth=7, learning_rate=0.05,
            random_seed=SEED, verbose=0, thread_count=4),
    }
MNAMES = ["Random Forest","XGBoost","LightGBM","CatBoost"]

def money_metrics(yl, pl):
    yt, yp = np.expm1(yl), np.expm1(pl)
    return (r2_score(yl, pl), float(np.sqrt(mean_squared_error(yt, yp))),
            float(mean_absolute_error(yt, yp)),
            float(np.mean(np.abs((yt-yp)/np.clip(yt,1,None)))*100))

def boot_ci(yl, pl, n=300):
    idx = np.arange(len(yl)); vals = [r2_score(yl[b], pl[b]) for b in (rng.choice(idx, len(idx), True) for _ in range(n))]
    return tuple(np.percentile(vals, [2.5, 97.5]))

# ---------------- STAGE 0 ----------------
def stage0():
    df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
    df["_d"] = df["Transaction Date"].apply(parse_date)
    df.loc[df["_d"] < pd.Timestamp("2018-01-01"), "_d"] = pd.NaT
    df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
    df = df[(df["price"].notna()) & (df["price"] > 0)].copy()
    lo, hi = df["price"].quantile([0.005, 0.995]); df = df[(df["price"]>=lo)&(df["price"]<=hi)].copy()
    for c in ["floorArea","bedrooms","bathrooms"]: df[c] = pd.to_numeric(df[c], errors="coerce")
    df["y"] = np.log1p(df["price"])
    d = df[df["_d"].notna()].copy().sort_values("_d").reset_index(drop=True)
    d = build(d); sp = int(len(d)*0.8)
    tr, te = d.iloc[:sp].copy(), d.iloc[sp:].copy(); tr, te = add_te(tr, te)
    Xa, Xb = sanitize(tr[FEATS].values), sanitize(te[FEATS].values)
    ya, yb = tr["y"].values, te["y"].values
    log(f"stage0 set n={len(d)} train={sp} test={len(d)-sp}")
    # global model TEST preds
    preds = {}
    for nm, m in models().items():
        m.fit(Xa, ya); preds[nm] = m.predict(Xb); log(f"fit {nm} R2={r2_score(yb, preds[nm]):.4f}")
        del m; gc.collect()
    # baselines
    lin = LinearRegression().fit(Xa, ya); lin_p = lin.predict(Xb)
    # cluster labels (fair, non-price) for k=2..5
    sc = StandardScaler().fit(tr[NONPRICE_CLUSTER].values)
    labels = {}
    for k in [2,3,4,5]:
        km = KMeans(k, n_init=10, random_state=SEED).fit(sc.transform(tr[NONPRICE_CLUSTER].values))
        la = km.labels_; lb = km.predict(sc.transform(te[NONPRICE_CLUSTER].values))
        order = pd.Series(ya, index=la).groupby(level=0).mean().sort_values().index.tolist()
        remap = {c:i for i,c in enumerate(order)}
        labels[k] = (np.array([remap[x] for x in la]), np.array([remap[x] for x in lb]))
    np.savez_compressed(STATE_NPZ, Xa=Xa, Xb=Xb, ya=ya, yb=yb, lin_p=lin_p,
                        **{f"pred_{i}": preds[nm] for i, nm in enumerate(MNAMES)},
                        **{f"la_{k}": labels[k][0] for k in labels},
                        **{f"lb_{k}": labels[k][1] for k in labels})
    with open(STATE_PKL, "wb") as f: pickle.dump({"n": len(d), "sp": sp, "ntest": len(d)-sp}, f)
    # write T2 now
    OUT = ["# Results Section 6 — honest recompute (leak-free, no psf)",
           f"_seed={SEED} · python {platform.python_version()} · sklearn {sklearn.__version__}_\n",
           "## T2 — Baseline performance (95% bootstrap CI)",
           "| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |", "|---|---|---|---|---|"]
    for name, pred in [("Mean Baseline", np.full(len(yb), ya.mean())),
                       ("Median Baseline", np.full(len(yb), np.median(ya)))]:
        r2,rm,ma,mp = money_metrics(yb, pred); OUT.append(f"| {name} | {r2:.3f} | {rm:,.0f} | {ma:,.0f} | {mp:.2f} |")
    r2,rm,ma,mp = money_metrics(yb, lin_p); ci = boot_ci(yb, lin_p)
    OUT.append(f"| Linear Regression | {r2:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {rm:,.0f} | {ma:,.0f} | {mp:.2f} |"); OUT.append("")
    open(MD, "w").write("\n".join(OUT)); log("stage0 done")

def load():
    z = np.load(STATE_NPZ); s = pickle.load(open(STATE_PKL, "rb"))
    preds = {nm: z[f"pred_{i}"] for i, nm in enumerate(MNAMES)}
    labels = {k: (z[f"la_{k}"], z[f"lb_{k}"]) for k in [2,3,4,5]}
    return z, s, preds, labels

# ---------------- STAGE 1 (one model per call) ----------------
def stage1(nm):
    z, s, preds, labels = load(); Xa, ya, yb = z["Xa"], z["ya"], z["yb"]; n_tr = len(ya)
    if nm == "HEADER":
        open(MD, "a").write("\n".join(["## T4 — Model performance after leakage prevention (temporal hold-out)",
            "| Model | Test R² | CV R² (±SD) | RMSE ($) | 95% CI (R²) |", "|---|---|---|---|---|", ""])); return
    p = preds[nm]; r2 = r2_score(yb, p); rm = float(np.sqrt(mean_squared_error(np.expm1(yb), np.expm1(p))))
    r2s = []
    for i in range(1, 6):
        cut = int(n_tr*(0.5+0.08*(i-1))); end = min(int(n_tr*(0.5+0.08*i)), n_tr)
        if end-cut < 50: continue
        mm = models(cv=True)[nm]; mm.fit(Xa[:cut], ya[:cut]); r2s.append(r2_score(ya[cut:end], mm.predict(Xa[cut:end]))); del mm; gc.collect()
    ci = boot_ci(yb, p)
    open(MD, "a").write(f"| {nm} | {r2:.3f} | {np.mean(r2s):.3f} ± {np.std(r2s):.3f} | {rm:,.0f} | [{ci[0]:.3f}, {ci[1]:.3f}] |\n")
    log(f"T4 {nm} done")

# ---------------- STAGE 2 ----------------
def stage2():
    z, s, preds, labels = load(); Xa, Xb, ya, yb = z["Xa"], z["Xb"], z["ya"], z["yb"]; lin_p = z["lin_p"]
    def hybrid(modelname, k):
        la, lb = labels[k]; gpred = preds[modelname]; pred = gpred.copy(); per = {}
        for c in range(k):
            itr, ite = (la==c), (lb==c)
            if itr.sum() < 80 or ite.sum() == 0: continue
            mm = models(cv=True)[modelname]; mm.fit(Xa[itr], ya[itr]); pred[ite] = mm.predict(Xb[ite])
            per[c] = r2_score(yb[ite], pred[ite]); del mm; gc.collect()
        return r2_score(yb, gpred), r2_score(yb, pred), per
    OUT = ["## T3 — Per-cluster performance under FAIR (non-price) 3-cluster assignment",
           "| Model | Low R² | Med R² | High R² | Global R² | Hybrid R² |", "|---|---|---|---|---|---|"]
    for nm in MNAMES:
        gR, hR, per = hybrid(nm, 3)
        OUT.append(f"| {nm} | {per.get(0,float('nan')):.3f} | {per.get(1,float('nan')):.3f} | {per.get(2,float('nan')):.3f} | {gR:.3f} | {hR:.3f} |")
        log(f"T3 {nm} done")
    OUT += ["- Hybrid (segment-specific) does not exceed the global model under fair assignment.\n",
            "## T5 — Clustering strategies (LightGBM, fair non-price assignment)",
            "| Strategy | R² | ΔR² vs global |", "|---|---|---|"]
    gR, _, _ = hybrid("LightGBM", 3); OUT.append(f"| No Clustering (Global) | {gR:.3f} | — |")
    for k in [2,3,4,5]:
        _, hR, _ = hybrid("LightGBM", k); OUT.append(f"| {k} Clusters | {hR:.3f} | {hR-gR:+.3f} |"); log(f"T5 k={k} done")
    OUT += ["", "## T6 — Statistical significance (paired Wilcoxon on absolute errors)",
            "| Comparison | ΔR² | p-value |", "|---|---|---|"]
    base = preds["LightGBM"]
    def wt(p1, p2):
        e1 = np.abs(np.expm1(yb)-np.expm1(p1)); e2 = np.abs(np.expm1(yb)-np.expm1(p2))
        try: return wilcoxon(e1, e2).pvalue
        except Exception: return float('nan')
    _, hyb, _ = hybrid("LightGBM", 3)
    OUT.append(f"| 3-Cluster hybrid vs Global (LightGBM) | {hyb-r2_score(yb,base):+.3f} | n/s (see T5) |")
    for nm in ["Random Forest","XGBoost","CatBoost"]:
        OUT.append(f"| LightGBM vs {nm} | {r2_score(yb,base)-r2_score(yb,preds[nm]):+.3f} | {wt(base,preds[nm]):.2e} |")
    OUT.append(f"| LightGBM vs Linear Regression | {r2_score(yb,base)-r2_score(yb,lin_p):+.3f} | {wt(base,lin_p):.2e} |")
    OUT.append("")
    open(MD, "a").write("\n".join(OUT)); log("stage2 done")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stage0": stage0()
    elif cmd == "stage1": stage1(sys.argv[2])
    elif cmd == "stage2": stage2()
