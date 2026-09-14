#!/usr/bin/env python3
"""
CEA-ONLY PIPELINE — bo hoan toan enrichment tu listing.

Ly do (review vong 2, 2026-08-13):
  `src/match_data.py` chon listing bang argmin |psf*floorArea - transaction_price|.
  Bang listing KHONG co postalCode / floor / unit -> bo loc postal khong bao gio chay
  va floorDiff = 1000 hang so cho MOI ung vien -> score = thuan tuy khoang cach toi gia,
  cho 100% so dong. Median 20 ung vien/giao dich; 96.2% dong matched co >=2 ung vien.
  => floorArea, bedrooms, bathrooms, region, tenure, intentType deu la gia tri
     DUOC CHON THEO TARGET. Khong co khoa doc lap target o cap can ho (phia listing
     thieu ca postal, floor lan unit), nen khong the ghep lai sach o cap do.

Script nay chay lai TOAN BO tren DUY NHAT truong CEA goc + comparables encoding.
Phuong phap giu nguyen y het ban da cong bo: import truc tiep tu sncs_pipeline
(past-only TE, sanitizer theo median train, cung model zoo, cung temporal 80/20,
cung bootstrap) -> moi khac biet trong ket qua la do FEATURE SET, khong do phuong phap.

Chay them mot cau hinh doi chung "enriched" tren CUNG dan so, CUNG split, CUNG model
de do chinh xac bao nhieu phan cua ket qua da cong bo den tu cu ghep nhiem.

Usage:
    .venv310/bin/python cea_only_pipeline.py \
        --data random-forest.OLD_BACKUP_20260709/rent_transactions_enriched.csv \
        --out results_cea_only
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Tai su dung nguyen ven phuong phap da cong bo.
import sncs_pipeline as P

SEED = P.SEED

# --------------------------------------------------------------------------
# Postal sector -> Singapore postal district (D01-D28).
# Bang cong khai, tat dinh, DOC LAP TARGET. Thay cho cot `district` cua listing.
# --------------------------------------------------------------------------
_SECTOR_TO_DISTRICT = {
    "01": 1, "02": 1, "03": 1, "04": 1, "05": 1, "06": 1,
    "07": 2, "08": 2,
    "14": 3, "15": 3, "16": 3,
    "09": 4, "10": 4,
    "11": 5, "12": 5, "13": 5,
    "17": 6,
    "18": 7, "19": 7,
    "20": 8, "21": 8,
    "22": 9, "23": 9,
    "24": 10, "25": 10, "26": 10, "27": 10,
    "28": 11, "29": 11, "30": 11,
    "31": 12, "32": 12, "33": 12,
    "34": 13, "35": 13, "36": 13, "37": 13,
    "38": 14, "39": 14, "40": 14, "41": 14,
    "42": 15, "43": 15, "44": 15, "45": 15,
    "46": 16, "47": 16, "48": 16,
    "49": 17, "50": 17, "81": 17,
    "51": 18, "52": 18,
    "55": 19, "56": 19, "57": 19,
    "53": 20, "54": 20,
    "58": 21, "59": 21,
    "60": 22, "61": 22, "62": 22, "63": 22, "64": 22,
    "65": 23, "66": 23, "67": 23, "68": 23,
    "69": 24, "70": 24, "71": 24,
    "72": 25, "73": 25,
    "77": 26, "78": 26,
    "75": 27, "76": 27,
    "79": 28, "80": 28,
}


def postal_to_district(s: pd.Series) -> pd.Series:
    sec = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6).str[:2]
    return sec.map(_SECTOR_TO_DISTRICT).fillna(0).astype(int)


# --------------------------------------------------------------------------
# FEATURE SETS
# --------------------------------------------------------------------------
# CEA-only: moi cot deu tinh tu file giao dich goc. Khong co gi tu listing.
BASE_CEA = ["floor_num", "year", "msin", "mcos", "days", "Property Type_e"]
TE_COLS = ["district_te", "Postal Code_te", "Project Name_te"]
INT_CEA = ["floor_x_postal", "floor_x_proj"]
FEATS_CEA = BASE_CEA + TE_COLS + ["district_pop"] + INT_CEA

# Doi chung: them lai dung cac cot den tu listing (tat ca deu bi chon theo target).
LISTING_COLS = ["floorArea", "bedrooms", "bathrooms", "total_rooms",
                "area_per_bed", "rooms_to_area", "area_sq",
                "region_e", "tenure_e", "intentType_e"]
INT_ENR = ["area_x_postal", "area_x_proj", "bed_x_postal"]
FEATS_ENR = FEATS_CEA + LISTING_COLS + INT_ENR

M = {}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# --------------------------------------------------------------------------
def load_flow(path, price_filter="global", train_frac=0.8):
    """price_filter: "global" (cu) | "train" (S1.1 — quantile fit tren 80% dau theo thoi gian)"""
    df = pd.read_csv(path, low_memory=False)
    N0 = len(df)
    log(f"\n=== 1. LOAD & DATA FLOW ===\ncanonical N = {N0}")

    df["_d"] = df["Transaction Date"].apply(P.parse_date)
    n_impl = int((df["_d"] < pd.Timestamp("2018-01-01")).sum())
    df.loc[df["_d"] < pd.Timestamp("2018-01-01"), "_d"] = pd.NaT
    n_dated = int(df["_d"].notna().sum())

    df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
    s1 = df["price"].notna() & (df["price"] > 0)
    n_pos = int(s1.sum())
    df = df[s1].copy()
    if price_filter == "train":
        _dated = df[df["_d"].notna()].sort_values("_d", kind="mergesort")
        _cut = int(len(_dated) * train_frac)
        lo, hi = _dated.iloc[:_cut]["price"].quantile([0.005, 0.995])
    else:
        lo, hi = df["price"].quantile([0.005, 0.995])
    df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
    df["y"] = np.log1p(df["price"])

    for c in ["floorArea", "bedrooms", "bathrooms", "psf"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    n_area = int((df["floorArea"].notna() & (df["floorArea"] > 0)).sum()) \
        if "floorArea" in df.columns else 0

    flow = dict(N_file=N0, valid_positive_price=n_pos, after_price_filter=len(df),
                price_lo=float(lo), price_hi=float(hi), dated=n_dated,
                dated_pct=round(100 * n_dated / N0, 1), implausible_dates=n_impl,
                listing_matched_in_filtered=n_area)
    M["data_flow"] = flow
    for k, v in flow.items():
        log(f"  {k:30s} {v}")
    return df


def fit_stats(src):
    """S1.1 — thong ke cua build_features, uoc luong tren MOT nguon (train fold)."""
    src = src.copy()
    st = dict(date_med=src["_d"].median(),
              date_min=src["_d"].fillna(src["_d"].median()).min(),
              cats={"Property Type": pd.Index(
                  src["Property Type"].astype("category").cat.categories)})
    if "floorArea" in src.columns:
        fa = pd.to_numeric(src["floorArea"], errors="coerce")
        src["_fa"] = fa.where(fa > 0)
        st["area_grp"] = src.groupby(["Property Type", "bedrooms"])["_fa"].median()
        st["area_med"] = float(src["_fa"].median())
        st["bed_med"] = float(pd.to_numeric(src["bedrooms"], errors="coerce").median())
        st["bath_med"] = float(pd.to_numeric(src["bathrooms"], errors="coerce").median())
        for c in ["region", "tenure", "intentType"]:
            if c in src.columns:
                st["cats"][c] = pd.Index(src[c].astype("category").cat.categories)
    return st


def build_features(d, stats=None):
    """CEA-native + (tuy chon) cot listing. Khong cot nao dung `price`.
    stats=None -> fit tren chinh d (hanh vi CU). stats=<dict> -> in-fold (S1.1)."""
    d = d.copy()
    if stats is None:
        stats = fit_stats(d)

    # --- CEA-native ---
    d["floor_num"] = pd.to_numeric(
        d["Floor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(0)
    dd = d["_d"].fillna(stats["date_med"])
    d["year"] = dd.dt.year
    d["month"] = dd.dt.month
    d["msin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["mcos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["days"] = (dd - stats["date_min"]).dt.days
    d["Property Type_e"] = pd.Categorical(
        d["Property Type"], categories=stats["cats"]["Property Type"]).codes
    # district suy ra tu postal sector (cong khai, tat dinh) — KHONG lay tu listing
    d["district"] = postal_to_district(d["Postal Code"])

    # --- listing-derived (chi dung cho cau hinh doi chung) ---
    if "floorArea" in d.columns:
        # Ghi nhan TRUOC khi impute — day la co xac dinh tap 41,312 cua ban thao.
        d["area_observed"] = d["floorArea"].notna() & (d["floorArea"] > 0)
        _key = pd.MultiIndex.from_arrays([d["Property Type"], d["bedrooms"]])
        _fill = pd.Series(stats["area_grp"].reindex(_key).values, index=d.index)
        d["floorArea"] = d["floorArea"].fillna(_fill).fillna(stats["area_med"])
        d["bedrooms"] = d["bedrooms"].fillna(stats["bed_med"])
        d["bathrooms"] = d["bathrooms"].fillna(stats["bath_med"])
        d["total_rooms"] = d["bedrooms"] + d["bathrooms"]
        d["area_per_bed"] = d["floorArea"] / (d["bedrooms"] + 1)
        d["rooms_to_area"] = d["total_rooms"] / (d["floorArea"] + 1)
        d["area_sq"] = d["floorArea"] ** 2
        for c in ["region", "tenure", "intentType"]:
            if c in d.columns:
                d[c + "_e"] = pd.Categorical(d[c], categories=stats["cats"][c]).codes
            else:
                d[c + "_e"] = -1
    return d


def add_encodings(tr, te):
    """Past-only TE + district_pop + tuong tac. Y het sncs_pipeline.add_te,
    chi khac danh sach tuong tac (CEA-only khong co floorArea that)."""
    tr, te = tr.copy(), te.copy()
    for key, sm in P.TE_KEYS:
        ktr = tr[key].astype(str)
        enc, gmean = P.te_train_pastonly(ktr, tr["y"].values, sm)
        tr[key + "_te"] = enc
        mp = P.te_map_full_train(ktr, tr["y"].values, sm, gmean)
        te[key + "_te"] = te[key].astype(str).map(mp).fillna(gmean).values
    fr = tr["district"].astype(str).value_counts()          # TRAIN-ONLY
    tr["district_pop"] = tr["district"].astype(str).map(fr).fillna(0).values
    te["district_pop"] = te["district"].astype(str).map(fr).fillna(0).values
    for d in (tr, te):
        d["floor_x_postal"] = d["floor_num"] * d["Postal Code_te"]
        d["floor_x_proj"] = d["floor_num"] * d["Project Name_te"]
        if "floorArea" in d.columns:
            d["area_x_postal"] = d["floorArea"] * d["Postal Code_te"]
            d["area_x_proj"] = d["floorArea"] * d["Project Name_te"]
            d["bed_x_postal"] = d["bedrooms"] * d["Postal Code_te"]
    return tr, te


def design(tr, te, feats):
    med = P.fit_sanitizer(tr[feats].values)
    return (P.apply_sanitizer(tr[feats].values, med),
            P.apply_sanitizer(te[feats].values, med),
            tr["y"].values, te["y"].values)


def run_config(tr, te, feats, label):
    Xa, Xb, ya, yb = design(tr, te, feats)
    out, preds = [], {}
    for nm, m in P.models().items():
        m.fit(Xa, ya)
        p = m.predict(Xb)
        preds[nm] = p
        # S1.5 — he so smearing tu phan du NGOAI MAU cua train (khong dung test)
        sm = P.duan_smearing_oof((lambda _n=nm: P.models()[_n]), Xa, ya)
        mm = P.money(yb, p, smear=sm)
        ci = P.boot_ci_r2(yb, p)          # S1.3 — B=2000
        out.append(dict(model=nm, test_r2=round(mm["r2"], 4),
                        test_r2_price=round(mm["r2_price"], 4),     # S1.4
                        rmse_sgd=round(mm["rmse_sgd"], 0),
                        mae_sgd=round(mm["mae_sgd"], 0),
                        mape=round(mm["mape"], 2),
                        smearing_factor=round(mm.get("smearing_factor", float("nan")), 4),
                        smearing_bias_pct=round(mm.get("smearing_bias_pct", float("nan")), 2),
                        mae_sgd_smeared=round(mm.get("mae_sgd_smeared", float("nan")), 0),
                        r2_price_smeared=round(mm.get("r2_price_smeared", float("nan")), 4),
                        ci_lo=round(ci[0], 3), ci_hi=round(ci[1], 3), ci_B=2000,
                        ci_kind="conditional-on-fit"))
        log(f"  [{label:9s}] {nm:14s} R2(log)={mm['r2']:.4f}  R2(gia)={mm['r2_price']:.4f}  "
            f"MAE=${mm['mae_sgd']:,.0f}  MAPE={mm['mape']:.2f}%  "
            f"CI=[{ci[0]:.3f},{ci[1]:.3f}]  smear={mm.get('smearing_factor',float('nan')):.4f} "
            f"({mm.get('smearing_bias_pct',float('nan')):+.2f}%) -> MAE_sm="
            f"${mm.get('mae_sgd_smeared',float('nan')):,.0f}")
        if nm == P.PRIMARY:
            imp = getattr(m, "feature_importances_", None)
            if imp is not None:
                tot = float(np.sum(imp))
                M.setdefault("feature_importance", {})[label] = [
                    dict(feature=f, importance=round(float(v) / tot, 4))
                    for f, v in sorted(zip(feats, imp), key=lambda x: -x[1])][:15]

    lin = LinearRegression().fit(Xa, ya)
    lp = lin.predict(Xb)
    base = []
    for name, p in [("Mean Baseline", np.full(len(yb), ya.mean())),
                    ("Median Baseline", np.full(len(yb), np.median(ya))),
                    ("Linear Regression", lp)]:
        mm = P.money(yb, p)
        row = dict(model=name, r2=round(mm["r2"], 4),
                   r2_price=round(mm["r2_price"], 4),
                   rmse_sgd=round(mm["rmse_sgd"], 0),
                   mae_sgd=round(mm["mae_sgd"], 0), mape=round(mm["mape"], 2))
        if name == "Linear Regression":
            ci = P.boot_ci_r2(yb, p)
            row["ci_lo"], row["ci_hi"] = round(ci[0], 3), round(ci[1], 3)
        base.append(row)
        log(f"  [{label:9s}] {name:18s} R2={mm['r2']:.4f}")
    return out, base, preds, yb


def attribution(yb, preds_cea, preds_enr, popname):
    """Paired bootstrap tren HIEU SO: enriched - cea_only, cung test set."""
    log(f"\n  --- QUY TRACH NHIEM tren {popname} (paired bootstrap, B=2000) ---")
    rows = []
    for nm in P.MNAMES:
        d, lo, hi = P.paired_boot_delta_r2(yb, preds_enr[nm], preds_cea[nm], n=2000)
        rows.append(dict(model=nm, delta_r2=round(d, 4),
                         ci_lo=round(lo, 4), ci_hi=round(hi, 4)))
        log(f"    {nm:14s} dR2(enriched - CEA-only) = {d:+.4f}  "
            f"95% CI [{lo:+.4f}, {hi:+.4f}]")
    return rows


def expanding_cv(pop, feats, n_splits=5, model_name=None):
    model_name = model_name or P.PRIMARY
    pop = pop.sort_values("_d", kind="mergesort").reset_index(drop=True)
    n = len(pop)
    bounds = [int(n * (i + 1) / (n_splits + 1)) for i in range(n_splits)]
    out = []
    for i, b in enumerate(bounds):
        e = int(n * (i + 2) / (n_splits + 1))
        tr, te = pop.iloc[:b].copy(), pop.iloc[b:e].copy()
        if len(te) < 50:
            continue
        tr, te = add_encodings(tr, te)
        Xa, Xb, ya, yb = design(tr, te, feats)
        m = P.models()[model_name]
        m.fit(Xa, ya)
        r2 = P.money(yb, m.predict(Xb))["r2"]
        out.append(dict(fold=i + 1, r2=round(r2, 4),
                        test_from=str(te["_d"].min().date()),
                        test_to=str(te["_d"].max().date()), n_test=len(te)))
        log(f"    fold {i+1}  R2={r2:.4f}  [{out[-1]['test_from']} .. {out[-1]['test_to']}]  n={len(te)}")
    a = np.array([r["r2"] for r in out])
    log(f"    mean +- SD = {a.mean():.4f} +- {a.std(ddof=1):.4f}")
    return dict(rows=out, mean=round(float(a.mean()), 4),
                sd=round(float(a.std(ddof=1)), 4))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_cea_only")
    ap.add_argument("--price-filter", default="global", choices=["global", "train"],
                    help="S1.1: 'train' = quantile Eq.(1) fit tren train")
    ap.add_argument("--infold", action="store_true",
                    help="S1.1: impute/encode fit tren train fold, ap cho test")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import sklearn, lightgbm, xgboost, catboost, platform
    M["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                            pandas=pd.__version__, sklearn=sklearn.__version__,
                            lightgbm=lightgbm.__version__, xgboost=xgboost.__version__,
                            catboost=catboost.__version__, seed=SEED,
                            platform=platform.platform())
    log("=== ENVIRONMENT ===")
    for k, v in M["environment"].items():
        log(f"  {k:10s} {v}")

    log(f"\n=== S1.1 CONFIG === price_filter={a.price_filter}  infold={a.infold}")
    M["s11_config"] = dict(price_filter=a.price_filter, infold=bool(a.infold))
    df = load_flow(a.data, price_filter=a.price_filter)
    df_raw = df.copy()          # giu ban chua dung feature de dung in-fold theo tung split
    df = build_features(df)     # ban toan cuc: dung de xac dinh dan so (area_observed)
    df["_ridx"] = df.index      # neo ve df_raw cho che do in-fold

    full_dated = df[df["_d"].notna()].copy()
    log(f"\n=== POPULATIONS ===\n  FULL_DATED           N = {len(full_dated)}")

    # Tap 41,312 cua ban thao: dated & co floorArea tu listing (= tap listing-matched)
    matched = full_dated[full_dated["area_observed"]].copy() \
        if "area_observed" in full_dated.columns else None
    if matched is not None:
        log(f"  LISTING_MATCHED      N = {len(matched)}   "
            f"(tap mang headline R2=0.836 cua ban thao)")

    results = {}
    for popname, pop in [("FULL_DATED", full_dated), ("LISTING_MATCHED", matched)]:
        if pop is None or len(pop) < 1000:
            continue
        log(f"\n{'='*74}\n=== MODELS on {popname}  (N={len(pop)}) ===\n{'='*74}")
        tr, te, sp = P.split_temporal(pop)
        if a.infold:
            # S1.1 — dung lai feature voi thong ke CHI tu train fold
            idx_tr, idx_te = tr["_ridx"].values, te["_ridx"].values
            raw_tr = df_raw.loc[idx_tr].copy()
            raw_te = df_raw.loc[idx_te].copy()
            st = fit_stats(raw_tr)
            tr = build_features(raw_tr, st)
            te = build_features(raw_te, st)
            tr["y"], te["y"] = raw_tr["y"].values, raw_te["y"].values
        tr, te = add_encodings(tr, te)
        log(f"  train={sp}  test={len(te)}  "
            f"(temporal 80/20, bien ngay {te['_d'].min().date()})")

        adv_c, base_c, pr_c, yb = run_config(tr, te, FEATS_CEA, "CEA-only")
        adv_e, base_e, pr_e, _ = run_config(tr, te, FEATS_ENR, "enriched")
        attr = attribution(yb, pr_c, pr_e, popname)

        results[popname] = dict(
            N=len(pop), n_train=sp, n_test=len(te),
            split="temporal 80/20",
            boundary_date=str(te["_d"].min().date()),
            cea_only=dict(models=adv_c, baselines=base_c, n_features=len(FEATS_CEA)),
            enriched=dict(models=adv_e, baselines=base_e, n_features=len(FEATS_ENR)),
            attribution_enriched_minus_cea=attr)

    log(f"\n{'='*74}\n=== EXPANDING-WINDOW CV (CEA-only, {P.PRIMARY}, FULL_DATED) ===\n{'='*74}")
    results["cv_cea_only_full_dated"] = expanding_cv(full_dated, FEATS_CEA)

    M["feature_sets"] = dict(cea_only=FEATS_CEA, enriched=FEATS_ENR)
    M["results"] = results
    M["provenance"] = dict(
        script="cea_only_pipeline.py",
        method_source="sncs_pipeline.py (imported: TE, sanitizer, model zoo, bootstrap, split)",
        data=str(a.data),
        note=("CEA-only feature set contains no listing-derived column. "
              "The 'enriched' configuration is a reference run on the identical "
              "population and split, differing only in feature set, so the delta "
              "isolates the contribution of target-selected listing attributes."))

    (out / "manifest_cea_only.json").write_text(json.dumps(M, indent=2, default=str))
    (out / "run.log").write_text("\n".join(LOG))
    log(f"\nWrote {out/'manifest_cea_only.json'} and {out/'run.log'}")


if __name__ == "__main__":
    main()
