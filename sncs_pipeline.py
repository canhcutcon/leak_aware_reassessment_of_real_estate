#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sncs_pipeline.py — SNCS-D-26-00878 UNIFIED reproducible pipeline
================================================================
Sinh MỌI bảng của bản thảo từ MỘT script, MỘT môi trường, MỘT bộ số.

Thay thế toàn bộ: reproduce_results.py · revision_pipeline.py ·
results_section_recompute.py · improve_model.py · _cvtab.py ·
_protocol_cmp.py · enrichment_recompute.py

Mỗi con số xuất ra đều kèm provenance:
    population × prediction-time information × split × model × library version

--------------------------------------------------------------------------
CÁC LỖI ĐÃ SỬA SO VỚI BỘ SCRIPT CŨ (tham chiếu CODE_AUDIT_v2.md)
--------------------------------------------------------------------------
A0  Một script + một môi trường + environment manifest.
A1  tab:cluster_validation tính trên ĐÚNG tập canonical 61,346
    (bộ cũ vô tình tính trên tập real-area ~45,7xx).
A2  tab:cluster_characteristics sinh từ NHÃN K-MEANS THẬT,
    kèm đối chiếu với ngưỡng $3K/$6K thủ công của bộ cũ.
A3  Mô hình segment dùng ĐÚNG cấu hình như mô hình global
    (bộ cũ dùng models(cv=True) yếu hơn -> kết quả âm bị nhiễu).
A4  Expanding-window CV mã hoá lại target encoding BÊN TRONG từng fold
    (bộ cũ cắt fold trên ma trận đã mã hoá sẵn -> rò rỉ hai chiều).
A5  Không có hằng số "paper: ..." nào hard-code; mọi số đều recompute.
B1  Target encoding PAST-ONLY (expanding), bỏ KFold(shuffle=True).
C3  sanitize() dùng median của TRAIN cho cả train lẫn test.
2b  Thêm Step 2b: algebraic-composition detector (pre-registered theo đơn vị đo)
    -> bắt được psf bằng quy tắc, không phải bằng assert.
+   ΔR² kèm PAIRED bootstrap CI (hiệu ứng nhỏ hơn CI của từng mức riêng lẻ).

Usage:
    python sncs_pipeline.py --data rent_transactions_enriched.csv \
        --transactions src/storage/predict/transactions_rent_df.csv \
        --listings src/storage/data/rent_df.csv \
        --out results
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import sklearn
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import wilcoxon

import lightgbm
import xgboost
import catboost
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor

SEED = 42
RNG = np.random.default_rng(SEED)
M: dict = {}          # manifest
MD: list[str] = []    # markdown output


def log(*a):
    print(*a, flush=True)


def md(s=""):
    MD.append(s)


# =========================================================================
# MODEL ZOO — MỘT định nghĩa duy nhất cho cả bài.
# Global và segment dùng CHUNG hàm này (sửa A3).
# =========================================================================
def models() -> dict:
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=20, min_samples_split=5,
            max_features="sqrt", n_jobs=-1, random_state=SEED),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            n_jobs=-1, random_state=SEED, verbosity=0),
        "LightGBM": LGBMRegressor(
            n_estimators=500, num_leaves=63, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            n_jobs=-1, random_state=SEED, verbose=-1),
        "CatBoost": CatBoostRegressor(
            iterations=300, depth=7, learning_rate=0.05,
            random_seed=SEED, verbose=0, thread_count=-1),
    }


MNAMES = ["Random Forest", "XGBoost", "LightGBM", "CatBoost"]
# Mô hình trình bày chính. RF và LightGBM KHÔNG phân biệt được về mặt thống kê
# (CI của ΔR² chứa 0); chọn RF để tránh cherry-pick, không phải vì nó "tốt hơn".
PRIMARY = "Random Forest"
SECONDARY = "LightGBM"


# =========================================================================
# 0. HELPERS
# =========================================================================
def parse_date(x):
    if pd.isna(x):
        return pd.NaT
    s = str(x).strip()
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%b-%y", "%Y/%m/%d"):
        try:
            return pd.Timestamp(datetime.strptime(s, f))
        except Exception:
            pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def fit_sanitizer(Mtr: np.ndarray) -> np.ndarray:
    """Median của TRAIN, dùng cho cả train lẫn test (sửa C3)."""
    A = np.asarray(Mtr, float).copy()
    A[~np.isfinite(A)] = np.nan
    med = np.nanmedian(A, axis=0)
    return np.where(np.isfinite(med), med, 0.0)


def apply_sanitizer(Mx: np.ndarray, med: np.ndarray) -> np.ndarray:
    A = np.asarray(Mx, float).copy()
    A[~np.isfinite(A)] = np.nan
    idx = np.where(np.isnan(A))
    A[idx] = np.take(med, idx[1])
    return np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)


# ---- PAST-ONLY target encoding (sửa B1) --------------------------------
def te_train_pastonly(keys: pd.Series, y: np.ndarray, smoothing: float):
    """Expanding (past-only) smoothed target encoding cho train ĐÃ SORT theo ngày.

    Hàng thứ i chỉ dùng các hàng 0..i-1 (quá khứ nghiêm ngặt).
    Prior làm mượt dùng expanding global mean, cũng past-only.
    """
    d = pd.DataFrame({"k": np.asarray(keys), "y": np.asarray(y, float)})
    g = d.groupby("k")["y"]
    prior_sum = (g.cumsum() - d["y"]).to_numpy()
    prior_cnt = g.cumcount().to_numpy()
    gsum = (d["y"].cumsum() - d["y"]).to_numpy()
    gcnt = np.arange(len(d))
    gmean_exp = np.divide(gsum, np.maximum(gcnt, 1))
    gmean_exp[gcnt == 0] = d["y"].mean()          # hàng đầu: không có quá khứ
    enc = (prior_sum + gmean_exp * smoothing) / (prior_cnt + smoothing)
    return enc, float(d["y"].mean())


def te_map_full_train(keys: pd.Series, y: np.ndarray, smoothing: float, gmean: float):
    """Thống kê TOÀN train dùng để encode test (train đứng trước test -> past-only)."""
    g = pd.DataFrame({"k": np.asarray(keys), "y": np.asarray(y, float)}).groupby("k")["y"]
    m, c = g.mean(), g.count()
    return (m * c + gmean * smoothing) / (c + smoothing)


TE_KEYS = [("district", 10.0), ("Postal Code", 5.0), ("Project Name", 5.0)]

BASE = ["floorArea", "bedrooms", "bathrooms", "total_rooms", "area_per_bed",
        "rooms_to_area", "area_sq", "floor_num", "year", "msin", "mcos", "days",
        "Property Type_e", "region_e", "tenure_e", "intentType_e"]
TE_COLS = ["district_te", "Postal Code_te", "Project Name_te"]
INT_COLS = ["area_x_postal", "area_x_proj", "bed_x_postal"]
FEATS = BASE + TE_COLS + INT_COLS + ["district_pop"]
# Cụm phân khúc: CHỈ dùng covariate quan sát được lúc triển khai, không TE.
NONPRICE_CLUSTER = ["floorArea", "bedrooms", "bathrooms", "floor_num",
                    "Property Type_e", "region_e"]


def add_te(tr: pd.DataFrame, te: pd.DataFrame):
    """Gắn target encoding past-only. tr PHẢI đã sort theo ngày tăng dần."""
    tr, te = tr.copy(), te.copy()
    for key, sm in TE_KEYS:
        ktr = tr[key].astype(str)
        enc, gmean = te_train_pastonly(ktr, tr["y"].values, sm)
        tr[key + "_te"] = enc
        mp = te_map_full_train(ktr, tr["y"].values, sm, gmean)
        te[key + "_te"] = te[key].astype(str).map(mp).fillna(gmean).values
    fr = tr["district"].astype(str).value_counts()
    tr["district_pop"] = tr["district"].astype(str).map(fr).fillna(0).values
    te["district_pop"] = te["district"].astype(str).map(fr).fillna(0).values
    for d in (tr, te):
        d["area_x_postal"] = d["floorArea"] * d["Postal Code_te"]
        d["area_x_proj"] = d["floorArea"] * d["Project Name_te"]
        d["bed_x_postal"] = d["bedrooms"] * d["Postal Code_te"]
    return tr, te


def design_matrices(tr, te, feats=FEATS):
    tr, te = add_te(tr, te)
    med = fit_sanitizer(tr[feats].values)
    return (apply_sanitizer(tr[feats].values, med),
            apply_sanitizer(te[feats].values, med),
            tr["y"].values, te["y"].values)


def duan_smearing(y_log, p_log):
    """Duan (1983) smearing estimator [SEMINAL — định nghĩa gốc].

    Mô hình khớp trên thang log; `exp(ŷ)−1` là ước lượng **trung vị** có điều kiện,
    không phải **kỳ vọng**. Kỳ vọng là `E[exp(ŷ+ε)] − 1 = exp(ŷ)·E[exp(ε)] − 1`.
    Hệ số smearing `E[exp(ε)]` ước lượng bằng trung bình mẫu của `exp(phần dư)`.
    """
    r = np.asarray(y_log, float) - np.asarray(p_log, float)
    return float(np.mean(np.exp(r)))


def duan_smearing_oof(model_factory, Xtr, ytr, frac=0.8):
    """S1.5 — hệ số smearing từ phần dư NGOÀI MẪU của train.

    🔴 Bẫy: phần dư TRONG mẫu của Random Forest gần như bằng 0 (rừng khớp gần khít
    train) ⇒ hệ số ≈ 1 và bias biến mất một cách giả tạo. Phải dùng một lát cắt
    thời gian bên trong train: khớp trên 80% đầu, lấy phần dư trên 20% sau.
    Không đụng tới test.
    """
    cut = int(len(ytr) * frac)
    if cut < 100 or len(ytr) - cut < 50:
        return float("nan")
    m = model_factory()
    m.fit(Xtr[:cut], ytr[:cut])
    return duan_smearing(ytr[cut:], m.predict(Xtr[cut:]))


def money(yl, pl, smear=None):
    """Thang log VÀ thang giá song song (S1.4); tuỳ chọn hiệu chỉnh smearing (S1.5).

    `r2` giữ nguyên nghĩa cũ = R² trên thang log (mọi con số lịch sử so được).
    `r2_price` = R² trên thang giá — mốc 0,70–0,85 của văn liệu AVM là thang GIÁ,
    nên so với `r2` là so nhầm thang.
    """
    yt, yp = np.expm1(yl), np.expm1(pl)
    out = dict(r2=float(r2_score(yl, pl)),
               r2_price=float(r2_score(yt, yp)),
               rmse_sgd=float(np.sqrt(mean_squared_error(yt, yp))),
               mae_sgd=float(mean_absolute_error(yt, yp)),
               mape=float(np.mean(np.abs((yt - yp) / np.clip(yt, 1, None))) * 100))
    if smear is not None and np.isfinite(smear):
        yps = smear * np.exp(np.asarray(pl, float)) - 1.0
        out.update(smearing_factor=float(smear),
                   smearing_bias_pct=float((smear - 1.0) * 100),
                   r2_price_smeared=float(r2_score(yt, yps)),
                   rmse_sgd_smeared=float(np.sqrt(mean_squared_error(yt, yps))),
                   mae_sgd_smeared=float(mean_absolute_error(yt, yps)),
                   mape_smeared=float(np.mean(np.abs((yt - yps) / np.clip(yt, 1, None))) * 100))
    return out


def boot_ci_r2(y, p, n=2000, seed=None):   # S1.3 — B nâng 300 -> 2000
    """KTC 95% của R² bằng bootstrap trên TEST SET.

    ⚠️ Đây là KTC **conditional-on-fit**: mô hình được giữ cố định, chỉ tập test
    được lấy mẫu lại. Nó KHÔNG bao gồm bất định do việc chọn train, chọn siêu
    tham số, hay thứ tự trong-ngày (xem sàn nhiễu S1.2). Phải nói rõ trong bài.

    ⚠️ TÁI LẬP: `seed=None` dùng RNG cấp module — có TRẠNG THÁI, nên kết quả phụ
    thuộc SỐ LỆNH bootstrap đã chạy trước đó trong cùng process. Đó là hành vi đã
    sinh ra mọi artifact hiện hành, nên nó là mặc định. Gọi lại một mình hàm này
    sẽ KHÔNG ra cùng số; phải chạy lại cả pipeline theo đúng thứ tự. Truyền
    `seed=<int>` để có KTC độc lập thứ tự gọi (dùng cho mọi phân tích MỚI).
    """
    rng = RNG if seed is None else np.random.default_rng(seed)
    idx = np.arange(len(y))
    v = [r2_score(y[b], p[b]) for b in (rng.choice(idx, len(idx), True) for _ in range(n))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired_boot_delta_r2(y, p_a, p_b, n=2000, seed=None, return_observed=False):
    """CI 95% của ΔR² = R²(a) - R²(b) trên CÙNG resample (ghép cặp).

    Hiệu ứng segmentation ~0.003 nhỏ hơn nhiều so với nửa độ rộng CI của
    từng mức R² (~0.012); chỉ suy luận ghép cặp mới phân giải được.

    ⚠️ Giá trị thứ nhất trả về là TRUNG BÌNH BOOTSTRAP, không phải ΔR² quan sát.
    Với một đại lượng bằng 0 theo định nghĩa, hai cái KHÁC nhau (bootstrap bias).
    Muốn đại lượng quan sát thì truyền `return_observed=True` — khi đó hàm trả
    thêm phần tử thứ tư. Mặc định giữ nguyên 3-tuple để không phá call site nào.

    ⚠️ TÁI LẬP: xem ghi chú `seed` ở `boot_ci_r2`.
    """
    rng = RNG if seed is None else np.random.default_rng(seed)
    idx = np.arange(len(y))
    d = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), True)
        d.append(r2_score(y[b], p_a[b]) - r2_score(y[b], p_b[b]))
    d = np.asarray(d)
    out = (float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
    if return_observed:
        return out + (float(r2_score(y, p_a) - r2_score(y, p_b)),)
    return out


# =========================================================================
# 1. LOAD + DATA FLOW
# =========================================================================
def load_and_flow(path, price_filter="global", train_frac=0.8):
    """price_filter:
       "global" — quantile 0,5%/99,5% tính trên TOÀN BỘ dữ liệu (hành vi cũ)
       "train"  — S1.1: tính trên 80% ĐẦU theo thời gian của phần có ngày,
                  rồi áp cho cả tập. Bộ lọc là một quyết định HỌC ĐƯỢC từ
                  phân phối giá; ước lượng nó trên cả test là nhìn trước tương lai."""
    df = pd.read_csv(path, low_memory=False)
    N0 = len(df)
    log(f"\n=== 1. LOAD & DATA FLOW ===\ncanonical N = {N0}")

    df["_d"] = df["Transaction Date"].apply(parse_date)
    n_implausible = int((df["_d"] < pd.Timestamp("2018-01-01")).sum())
    df.loc[df["_d"] < pd.Timestamp("2018-01-01"), "_d"] = pd.NaT
    n_dated = int(df["_d"].notna().sum())

    df["price"] = pd.to_numeric(df["Transaction Price"], errors="coerce")
    s1 = df["price"].notna() & (df["price"] > 0)
    n_pos = int(s1.sum())
    df = df[s1].copy()
    if price_filter == "train":
        dated = df[df["_d"].notna()].sort_values("_d", kind="mergesort")
        cut = int(len(dated) * train_frac)
        lo, hi = dated.iloc[:cut]["price"].quantile([0.005, 0.995])
    elif price_filter == "global":
        lo, hi = df["price"].quantile([0.005, 0.995])
    else:
        raise ValueError(f"price_filter không hợp lệ: {price_filter}")
    df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
    n_filt = len(df)

    for c in ["floorArea", "bedrooms", "bathrooms", "psf"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["y"] = np.log1p(df["price"])
    n_area = int((df["floorArea"].notna() & (df["floorArea"] > 0)).sum())

    flow = dict(N_file=N0, valid_positive_price=n_pos, after_price_filter=n_filt,
                price_filter_fit_on=price_filter,
                price_lo=float(lo), price_hi=float(hi),
                dated=n_dated, dated_pct=round(100 * n_dated / N0, 1),
                implausible_dates=n_implausible,
                observed_area_in_filtered=n_area,
                observed_area_pct=round(100 * n_area / n_filt, 1))
    M["data_flow"] = flow
    for k, v in flow.items():
        log(f"  {k:28s} {v}")
    return df


# =========================================================================
# 2. LEAKAGE AUDIT — Algorithm 1 + Step 2b (algebraic composition)
# =========================================================================
# Đơn vị đo pre-registered theo schema. Target có đơn vị SGD.
UNITS = {
    "psf":        (("SGD",), ("sqft",)),
    "floorArea":  (("sqft",), ()),
    "bedrooms":   (("count",), ()),
    "bathrooms":  (("count",), ()),
    "floor_num":  (("level",), ()),
}
TARGET_UNIT = (("SGD",), ())
KEYWORDS = ["price", "value", "amount", "total", "revenue", "profit", "percentile"]


def _reduce(num, den):
    n, d = list(num), list(den)
    for u in list(n):
        if u in d:
            n.remove(u); d.remove(u)
    return tuple(sorted(n)), tuple(sorted(d))


def _unit_eq(a, b):
    return _reduce(*a) == _reduce(*b)


def leakage_audit(df, tau=0.80):
    """Trả về audit table: mỗi ứng viên -> cơ chế, quy tắc phát hiện, kết luận."""
    log("\n=== 2. LEAKAGE AUDIT (Algorithm 1 + Step 2b) ===")
    d = df.copy()
    d["proj_avg_incl"] = d.groupby("Project Name")["price"].transform("mean")
    d["mth_med_incl"] = d.groupby(d["_d"].dt.to_period("M"))["price"].transform("median")
    d["price_pct_in_mth"] = d.groupby(d["_d"].dt.to_period("M"))["price"].rank(pct=True)
    d["psf_f"] = d["psf"].fillna(d["psf"].median())

    cand = {"psf": "psf_f", "proj_avg_incl": "proj_avg_incl",
            "mth_med_incl": "mth_med_incl", "price_pct_in_mth": "price_pct_in_mth"}
    aggregate_incl_current = {"proj_avg_incl", "mth_med_incl", "price_pct_in_mth"}

    # Step 2b: pre-registered pairs — tích/thương có đơn vị TRÙNG đơn vị target
    pairs = []
    names = [n for n in UNITS if n in d.columns or n == "psf"]
    for i, f in enumerate(names):
        for g in names:
            if f == g:
                continue
            fu, gu = UNITS[f], UNITS[g]
            prod = (fu[0] + gu[0], fu[1] + gu[1])
            quot = (fu[0] + gu[1], fu[1] + gu[0])
            if _unit_eq(prod, TARGET_UNIT):
                pairs.append((f, g, "*"))
            if _unit_eq(quot, TARGET_UNIT):
                pairs.append((f, g, "/"))
    pairs = sorted(set(tuple(sorted(p[:2])) + (p[2],) for p in pairs))
    log(f"  Step 2b pre-registered pairs (unit-matched to target): {pairs}")

    # QUAN TRỌNG: đánh giá trên các hàng mà CẢ HAI thành phần đều quan sát thật.
    # Nếu impute trước rồi mới tính tương quan, missingness sẽ làm loãng quan hệ
    # đại số và che mất chính cái leak cần bắt (psf: r rơi từ ~1.0 xuống ~0.69).
    algebraic_hits, algebraic_log = {}, []
    for f, g, op in pairs:
        raw_f = d[f] if f in d.columns else d[cand[f]]
        raw_g = d[g] if g in d.columns else d[cand[g]]
        obs = raw_f.notna() & (raw_f != 0) & raw_g.notna() & (raw_g != 0)
        sub_f, sub_g = raw_f[obs], raw_g[obs]
        comp = sub_f * sub_g if op == "*" else sub_f / sub_g
        r_obs = float(np.corrcoef(comp, d.loc[obs, "price"])[0, 1])

        # đối chứng: cùng phép tính nhưng SAU khi median-impute (cách làm sai)
        imp_f = raw_f.fillna(raw_f.median())
        imp_g = raw_g.fillna(raw_g.median())
        comp_i = imp_f * imp_g if op == "*" else imp_f / imp_g.replace(0, np.nan)
        r_imp = float(np.corrcoef(pd.Series(comp_i).fillna(comp_i.median()), d["price"])[0, 1])

        algebraic_log.append(dict(pair=f"{f} {op} {g}", n_both_observed=int(obs.sum()),
                                  corr_observed_only=round(r_obs, 4),
                                  corr_after_imputation=round(r_imp, 4),
                                  flagged=bool(abs(r_obs) > tau)))
        log(f"    corr({f} {op} {g}, price) = {r_obs:+.4f} on n={int(obs.sum())} "
            f"both-observed rows  [after imputation it would read {r_imp:+.4f}]")
        if abs(r_obs) > tau:
            for nm in (f, g):
                if nm in cand:
                    algebraic_hits[nm] = (f"{f} {op} {g}", r_obs)

    rows = []
    for name, col in cand.items():
        r_marg = float(np.corrcoef(d[col].fillna(d[col].median()), d["y"])[0, 1])
        rules, mech = [], []
        if abs(r_marg) > tau:
            rules.append("Step 1 (corr)")
            mech.append("marginal correlation with target")
        if any(k in name.lower() for k in KEYWORDS):
            rules.append("Step 2 (keyword)")
            mech.append("name matches derived-feature keyword")
        if name in aggregate_incl_current:
            rules.append("Step 3 (aggregation incl. current obs)")
            mech.append("group statistic contains the row's own target")
        if name in algebraic_hits:
            expr, rr = algebraic_hits[name]
            rules.append("Step 2b (algebraic composition)")
            mech.append(f"reconstructs target via {expr} (r={rr:+.2f})")
        rows.append(dict(feature=name, marginal_r=round(r_marg, 4),
                         mechanism="; ".join(mech) or "-",
                         detected_by="; ".join(rules) or "NOT DETECTED",
                         excluded=bool(rules)))
        log(f"  {name:18s} |r|={abs(r_marg):.3f}  -> {rows[-1]['detected_by']}")

    M["leakage_audit"] = dict(tau=tau, pre_registered_pairs=[list(p) for p in pairs],
                              algebraic_composition=algebraic_log, rows=rows)
    return d, list(cand.keys())


# =========================================================================
# 3. FEATURES + POPULATIONS
# =========================================================================
CAT_COLS = ["Property Type", "region", "tenure", "intentType"]


def fit_feature_stats(src):
    """S1.1 — mọi thống kê của build_features, ước lượng TRÊN MỘT NGUỒN DUY NHẤT.

    Gọi với `src = train fold` để có in-fold imputation. Gọi với `src = d` (mặc
    định của build_features) thì tái lập chính xác hành vi toàn cục cũ.

    Gồm bốn nhóm — cả bốn đều là tham số HỌC ĐƯỢC, không phải hằng số:
      1. median floorArea theo (Property Type, bedrooms) + median toàn cục dự phòng
      2. median bedrooms / bathrooms
      3. gốc thời gian: median `_d` để điền khuyết, min `_d` cho `days`
      4. bảng mã category — PHẢI cố định, nếu không train và test mã hoá lệch nhau
    """
    src = src.copy()
    fa = pd.to_numeric(src["floorArea"], errors="coerce")
    src["_fa"] = fa.where(fa > 0)
    return dict(
        area_grp=src.groupby(["Property Type", "bedrooms"])["_fa"].median(),
        area_med=float(src["_fa"].median()),
        bed_med=float(pd.to_numeric(src["bedrooms"], errors="coerce").median()),
        bath_med=float(pd.to_numeric(src["bathrooms"], errors="coerce").median()),
        date_med=src["_d"].median(),
        date_min=src["_d"].fillna(src["_d"].median()).min(),
        cats={c: pd.Index(pd.Series(src[c].astype("category").cat.categories))
              for c in CAT_COLS},
    )


def build_features(d, stats=None):
    """stats=None  -> fit trên chính d  (hành vi CŨ, toàn cục; giữ để đối chứng)
    stats=<dict>   -> fit trên train fold  (S1.1, mặc định mới của pipeline)"""
    d = d.copy()
    d["area_observed"] = d["floorArea"].notna() & (d["floorArea"] > 0)
    if stats is None:
        stats = fit_feature_stats(d)

    grp = stats["area_grp"]
    key = pd.MultiIndex.from_arrays([d["Property Type"], d["bedrooms"]])
    fill = pd.Series(grp.reindex(key).values, index=d.index)
    d["floorArea"] = d["floorArea"].fillna(fill).fillna(stats["area_med"])
    d["bedrooms"] = d["bedrooms"].fillna(stats["bed_med"])
    d["bathrooms"] = d["bathrooms"].fillna(stats["bath_med"])

    d["total_rooms"] = d["bedrooms"] + d["bathrooms"]
    d["area_per_bed"] = d["floorArea"] / (d["bedrooms"] + 1)
    d["rooms_to_area"] = d["total_rooms"] / (d["floorArea"] + 1)
    d["area_sq"] = d["floorArea"] ** 2
    d["floor_num"] = pd.to_numeric(
        d["Floor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(0)
    dd = d["_d"].fillna(stats["date_med"])
    d["year"] = dd.dt.year
    d["month"] = dd.dt.month
    d["msin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["mcos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["days"] = (dd - stats["date_min"]).dt.days
    for c in CAT_COLS:
        d[c + "_e"] = pd.Categorical(d[c], categories=stats["cats"][c]).codes
    return d


def build_features_split(tr_raw, te_raw):
    """S1.1 — dựng feature cho một cặp (train, test) với thống kê CHỈ từ train."""
    stats = fit_feature_stats(tr_raw)
    return build_features(tr_raw, stats), build_features(te_raw, stats), stats


INFOLD_RAW = None   # S1.1 — khung CHƯA dựng feature; main() gán khi chạy --infold


def infold_pair(a, b):
    """S1.1 — dựng lại feature cho cặp (train, test) với thống kê CHỈ từ train.

    Điểm chèn nằm ở split_temporal và expanding_cv, tức MỌI đường đi có chia tập
    đều đi qua đây. Nếu `INFOLD_RAW is None` thì trả nguyên trạng (hành vi cũ).
    """
    if INFOLD_RAW is None:
        return a, b
    ra, rb = INFOLD_RAW.loc[a["_ridx"]].copy(), INFOLD_RAW.loc[b["_ridx"]].copy()
    st = fit_feature_stats(ra)
    fa, fb = build_features(ra, st), build_features(rb, st)
    fa["_ridx"], fb["_ridx"] = ra.index, rb.index
    return fa.reset_index(drop=True), fb.reset_index(drop=True)


def split_temporal(pop, frac=0.8):
    pop = pop.sort_values("_d", kind="mergesort").reset_index(drop=True)
    sp = int(len(pop) * frac)
    tr, te = infold_pair(pop.iloc[:sp].copy(), pop.iloc[sp:].copy())
    return tr, te, sp


# =========================================================================
# 4. CLUSTERING — Bảng 4 & Bảng 5 trên CÙNG tập canonical (sửa A1, A2)
# =========================================================================
def clustering_tables(df_canonical):
    log("\n=== 4. CLUSTERING (canonical set) ===")
    X = df_canonical[["y"]].values
    n = len(X)
    log(f"  clustering population N = {n}")
    tab4 = []
    for k in range(2, 8):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        lab = km.labels_
        tab4.append(dict(
            K=k,
            silhouette=round(float(silhouette_score(X, lab, sample_size=min(10000, n),
                                                    random_state=SEED)), 3),
            davies_bouldin=round(float(davies_bouldin_score(X, lab)), 3),
            calinski_harabasz=round(float(calinski_harabasz_score(X, lab)), 0),
            wcss=round(float(km.inertia_), 0)))
        log(f"  K={k}  sil={tab4[-1]['silhouette']:.3f}  DB={tab4[-1]['davies_bouldin']:.3f}"
            f"  CH={tab4[-1]['calinski_harabasz']:.0f}  WCSS={tab4[-1]['wcss']:.0f}")
    # K được chọn bằng cực đại Silhouette — TÍNH RA, không hardcode.
    k_best = max(tab4, key=lambda r: r["silhouette"])["K"]
    log(f"  --> silhouette-maximising K = {k_best}")
    M["tab_cluster_validation"] = dict(population="canonical price-filtered",
                                       N=n, k_silhouette_max=k_best,
                                       selection_rule="argmax silhouette; larger K reported "
                                                      "as sensitivity analysis only",
                                       rows=tab4)

    # Đặc trưng cụm từ NHÃN K-MEANS THẬT tại K cực đại Silhouette
    kmb = KMeans(k_best, n_init=10, random_state=SEED).fit(X)
    lab = kmb.labels_
    order = pd.Series(df_canonical["price"].values).groupby(lab).mean().sort_values().index
    remap = {c: i for i, c in enumerate(order)}
    seg = np.array([remap[x] for x in lab])
    labels = [f"Segment {i+1}" for i in range(k_best)]
    chars, bounds = [], []
    for i, nm in enumerate(labels):
        s = df_canonical[seg == i]
        fa = pd.to_numeric(s["floorArea"], errors="coerce")
        bd = pd.to_numeric(s["bedrooms"], errors="coerce")
        chars.append(dict(segment=nm, size=int(len(s)),
                          pct=round(100 * len(s) / n, 1),
                          price_min=float(s["price"].min()),
                          price_max=float(s["price"].max()),
                          mean_price=round(float(s["price"].mean()), 0),
                          avg_floor_area=round(float(fa.mean()), 1),
                          n_area_observed=int(fa.notna().sum()),
                          avg_bedrooms=round(float(bd.mean()), 2),
                          n_bed_observed=int(bd.notna().sum())))
        bounds.append((float(s["price"].min()), float(s["price"].max())))
        log(f"  {nm:14s} n={len(s):6d} ({chars[-1]['pct']:4.1f}%) "
            f"price [{bounds[-1][0]:.0f}, {bounds[-1][1]:.0f}] mean={chars[-1]['mean_price']:.0f}")

    M["tab_cluster_characteristics"] = dict(
        population="canonical price-filtered", N=n,
        source=f"K-means labels at silhouette-maximising K={k_best}",
        K=k_best, rows=chars, kmeans_price_boundaries=bounds)

    # ------------------------------------------------------------------
    # BẢNG RIÊNG: rule-based rent bands (<$3K / $3–6K / >$6K).
    # Đây là quy tắc NGƯỠNG THỦ CÔNG dùng cho mục đích mô tả/thực hành.
    # KHÔNG phải kết quả K-means và không được gọi là K-means.
    # ------------------------------------------------------------------
    thr = np.where(df_canonical["price"] < 3000, 0,
                   np.where(df_canonical["price"] <= 6000, 1, 2))
    band_names = ["< $3,000", "$3,000 – $6,000", "> $6,000"]
    bands = []
    for i, nm in enumerate(band_names):
        s = df_canonical[thr == i]
        fa = pd.to_numeric(s["floorArea"], errors="coerce")
        bd = pd.to_numeric(s["bedrooms"], errors="coerce")
        bands.append(dict(band=nm, size=int(len(s)), pct=round(100 * len(s) / n, 1),
                          mean_price=round(float(s["price"].mean()), 0),
                          avg_floor_area=round(float(fa.mean()), 1),
                          n_area_observed=int(fa.notna().sum()),
                          avg_bedrooms=round(float(bd.mean()), 2),
                          n_bed_observed=int(bd.notna().sum())))
        log(f"  band {nm:18s} n={len(s):6d} ({bands[-1]['pct']:4.1f}%) "
            f"mean={bands[-1]['mean_price']:.0f}")
    # mức trùng khớp chỉ để cảnh báo rằng hai cách phân đoạn KHÁC nhau
    if k_best == 3:
        seg3 = seg
    else:
        k3 = KMeans(3, n_init=10, random_state=SEED).fit(X)
        o3 = pd.Series(df_canonical["price"].values).groupby(k3.labels_).mean().sort_values().index
        r3 = {c: i for i, c in enumerate(o3)}
        seg3 = np.array([r3[x] for x in k3.labels_])
    agree = float((thr == seg3).mean())
    log(f"  agreement rule-based bands vs K-means(K=3) = {agree:.4f}")
    M["tab_rule_based_bands"] = dict(
        population="canonical price-filtered", N=n,
        source="MANUAL price thresholds — descriptive only, NOT a clustering result",
        rows=bands, agreement_with_kmeans_k3=round(agree, 4))
    return seg


# =========================================================================
# 5. MODEL TABLES trên FULL_DATED
# =========================================================================
def model_tables(full_dated, leaky_names):
    log("\n=== 5. MODELS on FULL_DATED population ===")
    tr, te, sp = split_temporal(full_dated)
    log(f"  N={len(full_dated)}  train={sp}  test={len(te)}")
    Xa, Xb, ya, yb = design_matrices(tr, te)

    # --- clean models ---
    preds, tab_adv = {}, []
    for nm, m in models().items():
        m.fit(Xa, ya)
        p = m.predict(Xb)
        preds[nm] = p
        sm = duan_smearing_oof((lambda _n=nm: models()[_n]), Xa, ya)   # S1.5
        mm = money(yb, p, smear=sm)
        ci = boot_ci_r2(yb, p)                                          # S1.3 · B=2000
        tab_adv.append(dict(model=nm, test_r2=round(mm["r2"], 3),
                            test_r2_price=round(mm["r2_price"], 4),     # S1.4
                            rmse_sgd=round(mm["rmse_sgd"], 0),
                            mae_sgd=round(mm["mae_sgd"], 0),
                            mape=round(mm["mape"], 2),
                            smearing_factor=round(mm.get("smearing_factor", float("nan")), 4),
                            smearing_bias_pct=round(mm.get("smearing_bias_pct", float("nan")), 2),
                            mae_sgd_smeared=round(mm.get("mae_sgd_smeared", float("nan")), 0),
                            r2_price_smeared=round(mm.get("r2_price_smeared", float("nan")), 4),
                            ci_lo=round(ci[0], 3), ci_hi=round(ci[1], 3),
                            ci_B=2000, ci_kind="conditional-on-fit"))
        log(f"  clean  {nm:14s} R2(log)={mm['r2']:.4f}  R2(gia)={mm['r2_price']:.4f}  "
            f"MAE=${mm['mae_sgd']:,.0f}  CI=[{ci[0]:.3f},{ci[1]:.3f}]  "
            f"smear={mm.get('smearing_factor', float('nan')):.4f} "
            f"({mm.get('smearing_bias_pct', float('nan')):+.2f}%)")
        if nm == PRIMARY:
            imp = getattr(m, "feature_importances_", None)
            if imp is not None:
                tot = float(np.sum(imp))
                M["feature_importance"] = [
                    dict(feature=f, importance=round(float(v) / tot, 4))
                    for f, v in sorted(zip(FEATS, imp), key=lambda x: -x[1])]

    # --- leaky models (Bảng initial_results) ---
    tr2, te2 = tr.copy(), te.copy()
    LEAKY_FEATS = FEATS + leaky_names
    tr2, te2 = add_te(tr2, te2)
    med = fit_sanitizer(tr2[LEAKY_FEATS].values)
    XaL = apply_sanitizer(tr2[LEAKY_FEATS].values, med)
    XbL = apply_sanitizer(te2[LEAKY_FEATS].values, med)
    tab_init = []
    for nm, m in models().items():
        m.fit(XaL, ya)
        mm = money(yb, m.predict(XbL))
        tab_init.append(dict(model=nm, r2=round(mm["r2"], 4),
                             rmse_sgd=round(mm["rmse_sgd"], 0),
                             mae_sgd=round(mm["mae_sgd"], 0),
                             mape=round(mm["mape"], 2)))
        log(f"  LEAKY  {nm:14s} R2={mm['r2']:.4f}")

    # --- baselines ---
    lin = LinearRegression().fit(Xa, ya)
    lin_p = lin.predict(Xb)
    tab_base = []
    for name, p in [("Mean Baseline", np.full(len(yb), ya.mean())),
                    ("Median Baseline", np.full(len(yb), np.median(ya))),
                    ("Linear Regression", lin_p)]:
        mm = money(yb, p)
        row = dict(model=name, r2=round(mm["r2"], 3), rmse_sgd=round(mm["rmse_sgd"], 0),
                   mae_sgd=round(mm["mae_sgd"], 0), mape=round(mm["mape"], 2))
        if name == "Linear Regression":
            ci = boot_ci_r2(yb, p)
            row["ci_lo"], row["ci_hi"] = round(ci[0], 3), round(ci[1], 3)
        tab_base.append(row)
        log(f"  base   {name:18s} R2={mm['r2']:.4f}")

    M["tab_baseline_comparison"] = dict(population="FULL_DATED (area imputed)",
                                        N=len(full_dated), n_test=len(te),
                                        split="temporal 80/20", rows=tab_base)
    M["tab_advanced_model_performance"] = dict(population="FULL_DATED (area imputed)",
                                               N=len(full_dated), n_test=len(te),
                                               split="temporal 80/20",
                                               bootstrap_resamples=300, rows=tab_adv)
    M["tab_initial_results"] = dict(population="FULL_DATED (area imputed)",
                                    note="all four price-derived features retained",
                                    leaky_features=leaky_names, rows=tab_init)
    return tr, te, Xa, Xb, ya, yb, preds, lin_p


# =========================================================================
# 6. EXPANDING-WINDOW CV — mã hoá lại TE trong từng fold (sửa A4)
# =========================================================================
def expanding_cv(pop, model_name=PRIMARY, n_splits=5):
    log(f"\n=== 6. EXPANDING-WINDOW CV ({model_name}) — TE refit inside each fold ===")
    pop = pop.sort_values("_d", kind="mergesort").reset_index(drop=True)
    n = len(pop)
    # Lịch fold tương đương TimeSeriesSplit(n_splits): test size = n/(k+1),
    # train mở rộng dần. Giữ nguyên lịch của bản revision để kỳ test không đổi.
    folds = []
    for i in range(1, n_splits + 1):
        cut = int(n * i / (n_splits + 1))
        end = int(n * (i + 1) / (n_splits + 1)) if i < n_splits else n
        if end - cut < 100:
            continue
        a, b = infold_pair(pop.iloc[:cut].copy(), pop.iloc[cut:end].copy())
        Xa, Xb, ya, yb = design_matrices(a, b)
        m = models()[model_name]
        m.fit(Xa, ya)
        r2 = float(r2_score(yb, m.predict(Xb)))
        folds.append(dict(fold=i, r2=round(r2, 4),
                          train_start=str(a["_d"].min().date()),
                          train_end=str(a["_d"].max().date()),
                          test_start=str(b["_d"].min().date()),
                          test_end=str(b["_d"].max().date()),
                          n_train=len(a), n_test=len(b)))
        log(f"  fold {i}  R2={r2:.4f}  train {folds[-1]['train_start']}..{folds[-1]['train_end']}"
            f"  test {folds[-1]['test_start']}..{folds[-1]['test_end']}")
    arr = np.array([f["r2"] for f in folds])
    out = dict(model=model_name, folds=folds,
               mean=round(float(arr.mean()), 4),
               sd_ddof1=round(float(arr.std(ddof=1)), 4),
               sd_ddof0=round(float(arr.std(ddof=0)), 4))
    log(f"  mean {out['mean']:.4f} ± {out['sd_ddof1']:.4f} (ddof=1)")
    return out


# =========================================================================
# 7. SEGMENTATION — global và segment CÙNG cấu hình (sửa A3)
# =========================================================================
def segmentation(tr, te, Xa, Xb, ya, yb, preds):
    log("\n=== 7. SEGMENTATION (same model capacity for global and segments) ===")
    sc = StandardScaler().fit(tr[NONPRICE_CLUSTER].values)
    lab_cache = {}
    for k in [2, 3, 4, 5]:
        km = KMeans(k, n_init=10, random_state=SEED).fit(sc.transform(tr[NONPRICE_CLUSTER].values))
        la, lb = km.labels_, km.predict(sc.transform(te[NONPRICE_CLUSTER].values))
        order = pd.Series(ya).groupby(la).mean().sort_values().index.tolist()
        rm = {c: i for i, c in enumerate(order)}
        lab_cache[k] = (np.array([rm[x] for x in la]), np.array([rm[x] for x in lb]))

    def hybrid(model_name, k):
        la, lb = lab_cache[k]
        pred = preds[model_name].copy()
        per = {}
        for c in range(k):
            itr, ite = (la == c), (lb == c)
            if itr.sum() < 80 or ite.sum() == 0:
                continue
            m = models()[model_name]          # <- CÙNG cấu hình với global
            m.fit(Xa[itr], ya[itr])
            pred[ite] = m.predict(Xb[ite])
            per[c] = float(r2_score(yb[ite], pred[ite]))
        return pred, per

    t3 = []
    for nm in MNAMES:
        pred, per = hybrid(nm, 3)
        gR = float(r2_score(yb, preds[nm]))
        hR = float(r2_score(yb, pred))
        dm, dlo, dhi = paired_boot_delta_r2(yb, pred, preds[nm], n=2000)
        t3.append(dict(model=nm, low_r2=round(per.get(0, np.nan), 3),
                       med_r2=round(per.get(1, np.nan), 3),
                       high_r2=round(per.get(2, np.nan), 3),
                       global_r2=round(gR, 3), hybrid_r2=round(hR, 3),
                       delta=round(hR - gR, 4),
                       delta_ci_lo=round(dlo, 4), delta_ci_hi=round(dhi, 4)))
        log(f"  T3 {nm:14s} global={gR:.4f} hybrid={hR:.4f} Δ={hR-gR:+.4f} "
            f"paired CI [{dlo:+.4f}, {dhi:+.4f}]")

    gR = float(r2_score(yb, preds[PRIMARY]))
    t5 = [dict(strategy="No Clustering (Global)", r2=round(gR, 3), delta=None,
               delta_ci_lo=None, delta_ci_hi=None)]
    for k in [2, 3, 4, 5]:
        pred, _ = hybrid(PRIMARY, k)
        hR = float(r2_score(yb, pred))
        dm, dlo, dhi = paired_boot_delta_r2(yb, pred, preds[PRIMARY], n=2000)
        t5.append(dict(strategy=f"{k} Clusters", r2=round(hR, 3),
                       delta=round(hR - gR, 4),
                       delta_ci_lo=round(dlo, 4), delta_ci_hi=round(dhi, 4)))
        log(f"  T5 k={k}  R2={hR:.4f}  Δ={hR-gR:+.4f}  paired CI [{dlo:+.4f}, {dhi:+.4f}]")

    M["tab_cluster_performance"] = dict(
        population="FULL_DATED (area imputed)", assignment="K-means on deployment-time covariates",
        cluster_features=NONPRICE_CLUSTER, capacity="identical to global model", rows=t3)
    M["tab_clustering_comparison"] = dict(
        population="FULL_DATED (area imputed)", model=PRIMARY,
        equivalence_margin=0.01, rows=t5)
    return hybrid


# =========================================================================
# 8. ROUTING-RULE ABLATION (deployable vs oracle)
# =========================================================================
def routing_ablation(Xa, Xb, ya, yb, preds):
    log("\n=== 8. ROUTING-RULE ABLATION (deployable vs oracle) ===")
    g_pred_test = preds[PRIMARY]
    gR = float(r2_score(yb, g_pred_test))

    # cross-fitted past-only global predictions on TRAIN (không dùng y thật để route)
    k = 5
    oof = np.zeros_like(ya)
    n = len(ya)
    for i in range(k):
        cut = int(n * (i + 1) / (k + 1))
        end = int(n * (i + 2) / (k + 1))
        m = models()[PRIMARY]
        m.fit(Xa[:cut], ya[:cut])
        oof[cut:end] = m.predict(Xa[cut:end])
    oof[:int(n / (k + 1))] = ya[:int(n / (k + 1))].mean()

    def seg_r2(lab_tr, lab_te):
        pred = g_pred_test.copy()
        for c in np.unique(lab_tr):
            itr, ite = lab_tr == c, lab_te == c
            if itr.sum() < 80 or ite.sum() == 0:
                continue
            m = models()[PRIMARY]
            m.fit(Xa[itr], ya[itr])
            pred[ite] = m.predict(Xb[ite])
        return pred, float(r2_score(yb, pred))

    rows = []
    # (a) DEPLOYABLE: cả train lẫn test route bằng dự đoán (cross-fitted / global)
    q_dep = np.quantile(oof, [1 / 3, 2 / 3])
    pred_d, r_dep = seg_r2(np.digitize(oof, q_dep), np.digitize(g_pred_test, q_dep))
    dm, dlo, dhi = paired_boot_delta_r2(yb, pred_d, g_pred_test, n=2000)
    rows.append(dict(rule="deployable (both routed by cross-fitted prediction)",
                     r2=round(r_dep, 4), delta=round(r_dep - gR, 4),
                     delta_ci_lo=round(dlo, 4), delta_ci_hi=round(dhi, 4)))
    log(f"  deployable  R2={r_dep:.4f}  Δ={r_dep-gR:+.4f}  CI [{dlo:+.4f}, {dhi:+.4f}]")

    # (b) ORACLE DIAGNOSTIC: train route bằng y thật, test bằng dự đoán (bộ cũ)
    q_or = np.quantile(ya, [1 / 3, 2 / 3])
    pred_o, r_or = seg_r2(np.digitize(ya, q_or), np.digitize(g_pred_test, q_or))
    dm, dlo, dhi = paired_boot_delta_r2(yb, pred_o, g_pred_test, n=2000)
    rows.append(dict(rule="oracle diagnostic (train routed by observed y) — NOT deployable",
                     r2=round(r_or, 4), delta=round(r_or - gR, 4),
                     delta_ci_lo=round(dlo, 4), delta_ci_hi=round(dhi, 4)))
    log(f"  oracle      R2={r_or:.4f}  Δ={r_or-gR:+.4f}  CI [{dlo:+.4f}, {dhi:+.4f}]")

    M["routing_ablation"] = dict(global_r2=round(gR, 4), rows=rows)


# =========================================================================
# 9. τ SENSITIVITY (vai trò: chứng minh correlation screen bất lực)
# =========================================================================
def tau_sensitivity(tr, te, ya, yb, leaky_names, audit_rows):
    log("\n=== 9. τ SENSITIVITY (diagnostic: leaky features deliberately admitted) ===")
    tr2, te2 = add_te(tr.copy(), te.copy())
    rows = []
    corr = {r["feature"]: abs(r["marginal_r"]) for r in audit_rows}
    step2b = {r["feature"] for r in audit_rows if "Step 2b" in r["detected_by"]}
    for tau in [0.70, 0.75, 0.80, 0.85, 0.90]:
        surv_corr = [f for f in leaky_names if corr[f] <= tau]           # chỉ Step 1
        surv_full = [f for f in surv_corr if f not in step2b]            # + Step 2b
        out = {}
        for label, surv in [("corr_only", surv_corr), ("corr_plus_step2b", surv_full)]:
            feats = FEATS + surv
            med = fit_sanitizer(tr2[feats].values)
            Xa = apply_sanitizer(tr2[feats].values, med)
            Xb = apply_sanitizer(te2[feats].values, med)
            m = models()[PRIMARY]
            m.fit(Xa, ya)
            out[label] = dict(removed=len(leaky_names) - len(surv),
                              survivors=surv,
                              r2=round(float(r2_score(yb, m.predict(Xb))), 4))
        rows.append(dict(tau=tau, **out))
        log(f"  τ={tau}  corr-only: {out['corr_only']['removed']} removed, "
            f"R2={out['corr_only']['r2']:.4f}  |  +Step2b: "
            f"{out['corr_plus_step2b']['removed']} removed, R2={out['corr_plus_step2b']['r2']:.4f}")
    M["tab_tau_sensitivity"] = dict(
        population="FULL_DATED (area imputed)",
        note="diagnostic table: leaky candidates are deliberately admitted to show "
             "what the correlation screen alone fails to remove",
        rows=rows)


# =========================================================================
# 10. PROTOCOLS trên OBSERVED_AREA (tab:honest)
# =========================================================================
def protocol_table(observed_area):
    log("\n=== 10. PROTOCOLS on OBSERVED_AREA / listing-matched population ===")
    pop = observed_area.sort_values("_d", kind="mergesort").reset_index(drop=True)
    n = len(pop)
    log(f"  N = {n}")
    rows = []

    tr, te, sp = split_temporal(pop)
    Xa, Xb, ya, yb = design_matrices(tr, te)

    # Chạy CẢ HAI mô hình dẫn đầu để câu "không phân biệt được" kiểm chứng được
    preds_two = {}
    for nm in (PRIMARY, SECONDARY):
        mo = models()[nm]
        mo.fit(Xa, ya)
        preds_two[nm] = mo.predict(Xb)
    d, dlo, dhi = paired_boot_delta_r2(yb, preds_two[PRIMARY], preds_two[SECONDARY], n=2000)
    M["headline_model_comparison"] = dict(
        population="OBSERVED_AREA", a=PRIMARY, b=SECONDARY,
        r2_a=round(float(r2_score(yb, preds_two[PRIMARY])), 4),
        r2_b=round(float(r2_score(yb, preds_two[SECONDARY])), 4),
        delta_r2=round(float(r2_score(yb, preds_two[PRIMARY])
                             - r2_score(yb, preds_two[SECONDARY])), 4),
        delta_ci_lo=round(dlo, 4), delta_ci_hi=round(dhi, 4),
        indistinguishable=bool(dlo < 0 < dhi))
    log(f"  headline {PRIMARY} vs {SECONDARY}: Δ={M['headline_model_comparison']['delta_r2']:+.4f} "
        f"CI [{dlo:+.4f}, {dhi:+.4f}] "
        f"-> {'indistinguishable' if dlo < 0 < dhi else 'distinguishable'}")

    p = preds_two[PRIMARY]
    mm = money(yb, p)
    ci = boot_ci_r2(yb, p)
    rows.append(dict(protocol="Strict temporal hold-out (80/20)", r2=round(mm["r2"], 3),
                     mae_sgd=round(mm["mae_sgd"], 0), sd=None,
                     ci_lo=round(ci[0], 3), ci_hi=round(ci[1], 3)))
    log(f"  temporal      R2={mm['r2']:.4f}  MAE=${mm['mae_sgd']:,.0f}")
    median_rent = float(np.expm1(pop["y"]).median())
    M["observed_area_median_rent"] = round(median_rent, 0)
    M["observed_area_mae_pct_of_median"] = round(100 * mm["mae_sgd"] / median_rent, 1)

    # random 5-fold (vẫn dùng TE past-only theo thứ tự trong fold train)
    from sklearn.model_selection import KFold
    kf = KFold(5, shuffle=True, random_state=SEED)
    r = []
    for a, b in kf.split(pop):
        A = pop.iloc[a].sort_values("_d", kind="mergesort").reset_index(drop=True)
        B = pop.iloc[b].copy()
        Xa2, Xb2, ya2, yb2 = design_matrices(A, B)
        mm2 = models()[PRIMARY]
        mm2.fit(Xa2, ya2)
        r.append(float(r2_score(yb2, mm2.predict(Xb2))))
    rows.append(dict(protocol="Random 5-fold CV", r2=round(float(np.mean(r)), 3),
                     mae_sgd=None, sd=round(float(np.std(r, ddof=1)), 3),
                     ci_lo=None, ci_hi=None))
    log(f"  random 5-fold R2={np.mean(r):.4f} ± {np.std(r, ddof=1):.4f}")

    cv = expanding_cv(pop, PRIMARY)
    rows.append(dict(protocol="Rolling-origin CV (expanding window)", r2=cv["mean"],
                     mae_sgd=None, sd=cv["sd_ddof1"], ci_lo=None, ci_hi=None))

    M["tab_honest"] = dict(
        population="dated ∩ observed floor area (= listing-matched subset)",
        N=n, n_test=len(te), model=PRIMARY, rows=rows,
        rolling_origin_folds=cv["folds"])
    return rows


# =========================================================================
# 11. ENRICHMENT / AVAILABILITY
# =========================================================================
def enrichment(full_dated, observed_area, tx_path, ls_path):
    log("\n=== 11. ENRICHMENT / AVAILABILITY ===")
    out = {}
    try:
        tx = pd.read_csv(tx_path, low_memory=False)
        ls = pd.read_csv(ls_path, low_memory=False)
        N = len(tx)
        txp = tx["Project Name"].astype(str).str.strip().str.upper()
        lsp = ls["projectName"].astype(str).str.strip().str.upper()
        proj = set(lsp[lsp != "NAN"].unique())
        matched = txp.isin(proj) & (txp != "NAN")
        out["coverage"] = dict(N=int(N), matched=int(matched.sum()),
                               matched_pct=round(100 * matched.sum() / N, 1),
                               unmatched=int((~matched).sum()),
                               listings=int(len(ls)), distinct_projects=int(len(proj)),
                               listing_has_postal=bool(
                                   "postalCode" in ls.columns or "Postal Code" in ls.columns))
        pr = pd.to_numeric(tx["Transaction Price"], errors="coerce")
        qlo, qhi = pr.quantile([0.005, 0.995])
        pr = pr.where((pr >= qlo) & (pr <= qhi))
        out["selection_bias"] = dict(
            matched_n=int(pr[matched.values].notna().sum()),
            matched_mean=round(float(pr[matched.values].mean()), 0),
            matched_median=round(float(pr[matched.values].median()), 0),
            unmatched_n=int(pr[(~matched).values].notna().sum()),
            unmatched_mean=round(float(pr[(~matched).values].mean()), 0),
            unmatched_median=round(float(pr[(~matched).values].median()), 0))
        log(f"  coverage {out['coverage']['matched']}/{N} "
            f"({out['coverage']['matched_pct']}%)")
    except Exception as e:
        # B1-FIX 25/08: trước đây lỗi này bị nuốt im lặng, manifest ra đời thiếu
        # `coverage`/`selection_bias`, và make_jdiq_tables.py âm thầm rơi sang
        # nhánh regex quét log. Hai lần rơi im lặng nối nhau. Giờ để lại dấu.
        log(f"  🔴 [WARN] coverage/selection_bias SKIPPED: {e}")
        log(f"  🔴 Manifest sẽ THIẾU hai khối này. Truyền --transactions/--listings "
            f"đúng đường dẫn rồi chạy lại; ĐỪNG dùng manifest này để sinh Bảng 1.")
        out["_coverage_error"] = str(e)

    rows = []
    unmatched = full_dated[~full_dated["area_observed"]].copy()
    for label, pop in [("Full dated population (area imputed)", full_dated),
                       ("Observed-area / listing-matched subset", observed_area),
                       ("Unobserved-area / unmatched subset", unmatched)]:
        if len(pop) < 500:
            continue
        tr, te, sp = split_temporal(pop)
        Xa, Xb, ya, yb = design_matrices(tr, te)
        m = models()[PRIMARY]
        m.fit(Xa, ya)
        p = m.predict(Xb)
        mm = money(yb, p)
        ci = boot_ci_r2(yb, p)
        rows.append(dict(subset=label, N=len(pop), n_test=len(te),
                         r2=round(mm["r2"], 3), mae_sgd=round(mm["mae_sgd"], 0),
                         ci_lo=round(ci[0], 3), ci_hi=round(ci[1], 3)))
        log(f"  {label:44s} N={len(pop):6d} R2={mm['r2']:.4f} MAE=${mm['mae_sgd']:,.0f}")
    out["rows"] = rows
    M["tab_enrichment_results"] = out


# =========================================================================
# 12. PAIRED SIGNIFICANCE
# =========================================================================
def significance(yb, preds, lin_p, hybrid):
    log("\n=== 12. PAIRED SIGNIFICANCE ===")
    base = preds[PRIMARY]

    def wil(p1, p2):
        e1 = np.abs(np.expm1(yb) - np.expm1(p1))
        e2 = np.abs(np.expm1(yb) - np.expm1(p2))
        try:
            return float(wilcoxon(e1, e2).pvalue)
        except Exception:
            return float("nan")

    rows = []
    hyb, _ = hybrid(PRIMARY, 3)
    for label, other in ([("3-Cluster hybrid vs No Clustering", hyb)] +
                         [(f"{PRIMARY} vs {nm}", preds[nm]) for nm in MNAMES if nm != PRIMARY] +
                         [(f"{PRIMARY} vs Linear Regression", lin_p)]):
        a, b = (hyb, base) if label.startswith("3-Cluster") else (base, other)
        d, lo, hi = paired_boot_delta_r2(yb, a, b, n=2000)
        rows.append(dict(comparison=label, delta_r2=round(float(r2_score(yb, a) - r2_score(yb, b)), 4),
                         delta_ci_lo=round(lo, 4), delta_ci_hi=round(hi, 4),
                         wilcoxon_p=wil(a, b)))
        log(f"  {label:44s} Δ={rows[-1]['delta_r2']:+.4f} "
            f"CI [{lo:+.4f},{hi:+.4f}] p={rows[-1]['wilcoxon_p']:.2e}")
    M["tab_statistical_comparison"] = dict(
        paired_bootstrap_resamples=2000, equivalence_margin=0.01, rows=rows)


# =========================================================================
# 13. MLP + Table 1
# =========================================================================
def mlp_baseline(Xa, Xb, ya, yb):
    log("\n=== 13. MLP BASELINE ===")
    sc = StandardScaler().fit(Xa)
    mlp = MLPRegressor(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
                       max_iter=200, random_state=SEED, early_stopping=True)
    mlp.fit(sc.transform(Xa), ya)
    r2 = float(r2_score(yb, mlp.predict(sc.transform(Xb))))
    log(f"  MLP (128-64) R2={r2:.4f}")
    M["mlp_baseline"] = dict(architecture="128-64, ReLU, alpha=1e-3, max_iter=200, "
                                          "early_stopping=True (single fixed configuration, "
                                          "no hyper-parameter search)",
                             r2=round(r2, 4))


def table1(df_raw_path, df_filtered):
    log("\n=== 14. TABLE 1 ===")
    raw = pd.read_csv(df_raw_path, low_memory=False)
    n_raw = len(raw)
    vc = raw["Property Type"].value_counts(dropna=False)
    dist = [dict(property_type=str(k), n=int(v), pct=round(100 * v / n_raw, 1))
            for k, v in vc.items()]
    p = df_filtered["price"]
    d = df_filtered["_d"].dropna()
    M["tab_dataset_statistics"] = dict(
        N_total=n_raw,
        property_type_population="all rows in canonical file",
        property_type_distribution=dist,
        price_population="after [0.5%,99.5%] price filter",
        price_N=int(len(p)),
        price_mean=round(float(p.mean()), 0), price_median=round(float(p.median()), 0),
        price_sd=round(float(p.std(ddof=1)), 0),
        price_min=round(float(p.min()), 0), price_max=round(float(p.max()), 0),
        districts=int(raw["district"].nunique()),
        transaction_date_min=str(d.min().date()), transaction_date_max=str(d.max().date()))
    for r in dist:
        log(f"  {r['property_type']:22s} {r['n']:6d} ({r['pct']:4.1f}%)")
    log(f"  price mean={p.mean():,.0f} median={p.median():,.0f} sd={p.std(ddof=1):,.0f} "
        f"range=[{p.min():,.0f}, {p.max():,.0f}]")
    log(f"  transaction dates {d.min().date()} .. {d.max().date()}")


# =========================================================================
# MAIN
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rent_transactions_enriched.csv")
    ap.add_argument("--transactions", default="src/storage/predict/transactions_rent_df.csv")
    ap.add_argument("--listings", default="src/storage/data/rent_df.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--price-filter", default="global", choices=["global", "train"],
                    help="S1.1 — 'train': quantile Eq.(1) fit trên 80%% đầu theo thời gian")
    ap.add_argument("--infold", action="store_true",
                    help="S1.1 — impute/mã hoá fit trên train fold, áp cho test")
    args = ap.parse_args()

    import os
    os.makedirs(args.out, exist_ok=True)

    M["environment"] = dict(
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        sklearn=sklearn.__version__, lightgbm=lightgbm.__version__,
        xgboost=xgboost.__version__, catboost=catboost.__version__,
        seed=SEED, platform=platform.platform())
    M["primary_model"] = PRIMARY
    M["secondary_model"] = SECONDARY
    log("#" * 72)
    log("# sncs_pipeline.py — unified reproducible pipeline")
    for k, v in M["environment"].items():
        log(f"#   {k:10s} {v}")
    log("#" * 72)

    global INFOLD_RAW
    M["s11_config"] = dict(price_filter=args.price_filter, infold=bool(args.infold))
    log(f"\n=== S1.1 CONFIG === price_filter={args.price_filter}  infold={args.infold}")
    df = load_and_flow(args.data, price_filter=args.price_filter)
    df, leaky_names = leakage_audit(df)
    raw = df.copy()                    # trước khi dựng feature — nguồn cho in-fold
    df = build_features(df)
    df["_ridx"] = df.index             # neo về `raw`
    if args.infold:
        INFOLD_RAW = raw
    table1(args.data, df)

    canonical = df                                     # 61,346 sau lọc giá
    clustering_tables(canonical)

    full_dated = canonical[canonical["_d"].notna()].copy()
    observed_area = full_dated[full_dated["area_observed"]].copy()
    M["populations"] = dict(canonical=len(canonical), full_dated=len(full_dated),
                            observed_area=len(observed_area),
                            unobserved_area=len(full_dated) - len(observed_area))
    log(f"\npopulations: canonical={len(canonical)} full_dated={len(full_dated)} "
        f"observed_area={len(observed_area)}")

    tr, te, Xa, Xb, ya, yb, preds, lin_p = model_tables(full_dated, leaky_names)
    M["tab_cv_stability"] = expanding_cv(full_dated, PRIMARY)
    hybrid = segmentation(tr, te, Xa, Xb, ya, yb, preds)
    routing_ablation(Xa, Xb, ya, yb, preds)
    tau_sensitivity(tr, te, ya, yb, leaky_names, M["leakage_audit"]["rows"])
    significance(yb, preds, lin_p, hybrid)
    mlp_baseline(Xa, Xb, ya, yb)
    protocol_table(observed_area)
    enrichment(full_dated, observed_area, args.transactions, args.listings)

    with open(f"{args.out}/manifest.json", "w") as f:
        json.dump(M, f, indent=2, default=str)
    log(f"\nWROTE {args.out}/manifest.json")


if __name__ == "__main__":
    main()
