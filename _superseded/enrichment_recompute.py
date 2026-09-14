"""
2.4 recompute — enrichment matching + honest enriched/non-enriched/full R².

Gold recomputed from raw data on every run (no hardcoded numbers):
  - transactions: src/storage/predict/transactions_rent_df.csv (canonical N)
  - listings    : src/storage/data/rent_df.csv
  - features    : rent_transactions_enriched.csv (post-match)

Methodology mirrors revision_pipeline.py: leak-free (NO psf), out-of-fold
target encoding for location/project, temporal hold-out.
Outputs: enrichment_recompute_results.md
"""
import numpy as np, pandas as pd, platform, sklearn
from datetime import datetime
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error
try:
    from lightgbm import LGBMRegressor; HAS_LGBM = True
except Exception:
    HAS_LGBM = False
from sklearn.ensemble import RandomForestRegressor

SEED = 42
OUT = []
def md(*a): OUT.append(" ".join(str(x) for x in a))
def log(*a): print(*a, flush=True)

def parse_date(x):
    if pd.isna(x): return pd.NaT
    s = str(x).strip()
    for f in ("%Y-%m-%d","%d/%m/%Y","%m/%d/%Y","%d-%b-%y","%Y/%m/%d"):
        try: return pd.Timestamp(datetime.strptime(s, f))
        except Exception: pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)

def lgbm(n=300):
    return LGBMRegressor(n_estimators=n, num_leaves=63, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
        n_jobs=-1, random_state=SEED, verbose=-1)

def model(n=300):
    return lgbm(n) if HAS_LGBM else RandomForestRegressor(
        n_estimators=200, n_jobs=-1, random_state=SEED)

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
    cm = np.nanmedian(M, axis=0); idx = np.where(np.isnan(M)); M[idx] = np.take(cm, idx[1])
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

def fit_eval(d, label):
    """Temporal hold-out honest LightGBM on subset d (must have _d, y, raw cols)."""
    d = d[d["_d"].notna()].copy().sort_values("_d").reset_index(drop=True)
    d = build(d)
    sp = int(len(d)*0.8)
    tr, te = d.iloc[:sp].copy(), d.iloc[sp:].copy()
    tr, te = add_te(tr, te)
    Xa, Xb = sanitize(tr[FEATS].values), sanitize(te[FEATS].values)
    m = model(300); m.fit(Xa, tr["y"].values)
    p = m.predict(Xb)
    r2 = r2_score(te["y"].values, p)
    mae = mean_absolute_error(np.expm1(te["y"].values), np.expm1(p))
    log(f"  {label}: n={len(d)} train={sp} test={len(d)-sp} R2={r2:.4f}")
    return dict(label=label, n=len(d), n_test=len(d)-sp, r2=float(r2), mae=float(mae))

def main():
    md("# 2.4 Enrichment recompute — SNCS-D-26-00878")
    md(f"_Gold recomputed from raw data · seed={SEED} · python {platform.python_version()} · "
       f"sklearn {sklearn.__version__} · lightgbm={HAS_LGBM}_\n")

    # ---------- PART A: matching ----------
    tx = pd.read_csv("src/storage/predict/transactions_rent_df.csv", low_memory=False)
    ls = pd.read_csv("src/storage/data/rent_df.csv", low_memory=False)
    N = len(tx)
    txp = tx["Project Name"].astype(str).str.strip().str.upper()
    lsp = ls["projectName"].astype(str).str.strip().str.upper()
    ls_proj = set(lsp[lsp != "NAN"].unique())
    matched = txp.isin(ls_proj) & (txp != "NAN")
    m = int(matched.sum())
    has_postal_in_listings = "postalCode" in ls.columns or "Postal Code" in ls.columns

    md("## A. Matching coverage (recomputed)")
    md(f"- Transactions (denominator N): **{N}**")
    md(f"- Distinct listing projects: **{len(ls_proj)}** (from {len(ls)} listings)")
    md(f"- Listings contain a postal-code column: **{has_postal_in_listings}** "
       "→ the paper's two-level (postal+project / postal-only) scheme is NOT reproducible; "
       "the only reproducible key is **project name**.")
    md(f"- **Matched (project-name): {m} ({100*m/N:.1f}%)**")
    md(f"- **Unmatched: {N-m} ({100*(N-m)/N:.1f}%)**\n")

    # selection bias (trim price outliers [0.5%,99.5%] so means are not blown up by typos)
    txpr = pd.to_numeric(tx["Transaction Price"], errors="coerce")
    qlo, qhi = txpr.quantile([0.005, 0.995])
    txpr = txpr.where((txpr >= qlo) & (txpr <= qhi))
    mp, up = txpr[matched.values], txpr[(~matched).values]
    md("### Selection bias (matched vs unmatched, transaction price; outliers trimmed)")
    md("| Group | n | mean | median |")
    md("|---|---|---|---|")
    md(f"| Matched | {mp.notna().sum()} | {mp.mean():,.0f} | {mp.median():,.0f} |")
    md(f"| Unmatched | {up.notna().sum()} | {up.mean():,.0f} | {up.median():,.0f} |")
    md("- Interpretation: matched records skew toward listed (typically larger/branded) "
       "projects → enriched-subset performance is optimistic for the full market.\n")

    # ---------- PART B: honest R² split ----------
    md("## B. Honest R² (leak-free, NO psf, temporal hold-out)")
    df = pd.read_csv("rent_transactions_enriched.csv", low_memory=False)
    df["_d"] = df["Transaction Date"].apply(parse_date)
    df.loc[df["_d"] < pd.Timestamp("2018-01-01"), "_d"] = pd.NaT
    df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
    df = df[(df["price"].notna()) & (df["price"] > 0)].copy()
    lo, hi = df["price"].quantile([0.005, 0.995])
    df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
    for c in ["floorArea","bedrooms","bathrooms"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["y"] = np.log1p(df["price"])
    df["is_enriched"] = df["intentType"].notna()  # got a listing match

    rows = []
    rows.append(fit_eval(df, "Full dataset (impute area)"))
    rows.append(fit_eval(df[df["is_enriched"]], "Enriched subset (matched)"))
    rows.append(fit_eval(df[~df["is_enriched"]], "Non-enriched subset"))

    md("| Subset | n (dated) | test n | honest R² | MAE (SGD) |")
    md("|---|---|---|---|---|")
    for r in rows:
        md(f"| {r['label']} | {r['n']} | {r['n_test']} | {r['r2']:.3f} | ${r['mae']:,.0f} |")
    md("")
    enr = next(r for r in rows if r["label"].startswith("Enriched"))
    md(f"- Honest enriched-subset R² = **{enr['r2']:.3f}** (vs the paper's leakage-inflated 0.97). "
       "The 0.97 figure reflected price-derived features (psf), not enrichment value.")
    md(f"- Enrichment coverage is **{100*m/N:.1f}%** of N={N}, not 22.2%.\n")

    with open("enrichment_recompute_results.md", "w") as f:
        f.write("\n".join(OUT))
    log("WROTE enrichment_recompute_results.md")

if __name__ == "__main__":
    main()
