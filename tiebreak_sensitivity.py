#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tiebreak_sensitivity.py — độ nhạy của kết quả với thứ tự các bản ghi TRÙNG NGÀY

Vì sao cần: `Transaction Date` chỉ có độ phân giải NGÀY (~33 giao dịch/ngày trên
tập này). Do đó hai quyết định vốn được coi là "kỹ thuật thuần tuý" lại không
xác định duy nhất:

  1. hàng nào rơi vào train vs test tại ranh giới 80/20 (nếu ranh giới cắt giữa
     một ngày có nhiều giao dịch);
  2. thứ tự tích luỹ của target encoding past-only trong cùng một ngày.

Quan sát thúc đẩy: đổi `sort_values(kind=...)` từ quicksort (không ổn định) sang
mergesort (ổn định) — KHÔNG đổi gì khác — làm ΔR² của segmentation dịch tới 0.0135,
tức LỚN HƠN chính hiệu ứng đang được báo cáo.

Script này lặp lại phân tích với R hoán vị ngẫu nhiên trong-ngày và báo cáo
mean ± SD ± khoảng [min, max], biến một lựa chọn tuỳ tiện không được nêu thành
một bất định được định lượng.

Dùng lại NGUYÊN VẸN code của sncs_pipeline.py để đảm bảo cùng đường đi.

Usage:
    python tiebreak_sensitivity.py --data rent_transactions_enriched.csv \
        --reps 10 --out results
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import sncs_pipeline as P


def shuffle_within_date(pop: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Giữ nguyên thứ tự NGÀY, hoán vị ngẫu nhiên các hàng trong cùng một ngày."""
    rng = np.random.default_rng(seed)
    p = pop.copy()
    p["_tb"] = rng.random(len(p))
    return p.sort_values(["_d", "_tb"], kind="mergesort").reset_index(drop=True)


def one_rep(full_dated, observed_area, seed, model_names):
    out = {}
    pop = shuffle_within_date(full_dated, seed)
    sp = int(len(pop) * 0.8)
    tr, te = pop.iloc[:sp].copy(), pop.iloc[sp:].copy()
    Xa, Xb, ya, yb = P.design_matrices(tr, te)

    # global
    preds = {}
    for nm in model_names:
        m = P.models()[nm]
        m.fit(Xa, ya)
        preds[nm] = m.predict(Xb)
        out[f"global::{nm}"] = float(r2_score(yb, preds[nm]))

    # segmentation, CÙNG capacity
    sc = StandardScaler().fit(tr[P.NONPRICE_CLUSTER].values)
    for k in (2, 3):
        km = KMeans(k, n_init=10, random_state=P.SEED).fit(
            sc.transform(tr[P.NONPRICE_CLUSTER].values))
        la = km.labels_
        lb = km.predict(sc.transform(te[P.NONPRICE_CLUSTER].values))
        order = pd.Series(ya).groupby(la).mean().sort_values().index.tolist()
        rm = {c: i for i, c in enumerate(order)}
        la = np.array([rm[x] for x in la])
        lb = np.array([rm[x] for x in lb])
        for nm in model_names:
            pred = preds[nm].copy()
            for c in range(k):
                itr, ite = (la == c), (lb == c)
                if itr.sum() < 80 or ite.sum() == 0:
                    continue
                mm = P.models()[nm]
                mm.fit(Xa[itr], ya[itr])
                pred[ite] = mm.predict(Xb[ite])
            out[f"delta_k{k}::{nm}"] = float(r2_score(yb, pred) - r2_score(yb, preds[nm]))

    # headline trên OBSERVED_AREA
    pop2 = shuffle_within_date(observed_area, seed)
    sp2 = int(len(pop2) * 0.8)
    a2, b2 = pop2.iloc[:sp2].copy(), pop2.iloc[sp2:].copy()
    Xa2, Xb2, ya2, yb2 = P.design_matrices(a2, b2)
    m = P.models()[P.PRIMARY]
    m.fit(Xa2, ya2)
    p2 = m.predict(Xb2)
    out["observed_area_temporal_r2"] = float(r2_score(yb2, p2))
    out["observed_area_mae_sgd"] = float(
        np.mean(np.abs(np.expm1(yb2) - np.expm1(p2))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rent_transactions_enriched.csv")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--models", default="LightGBM,XGBoost")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    model_names = args.models.split(",")

    df = P.load_and_flow(args.data)
    df, _ = P.leakage_audit(df)
    df = P.build_features(df)
    full_dated = df[df["_d"].notna()].copy()
    observed_area = full_dated[full_dated["area_observed"]].copy()

    # số ngày và số giao dịch trên mỗi ngày -> cho biết mức độ mơ hồ
    per_day = full_dated.groupby(full_dated["_d"].dt.date).size()
    P.log(f"\n=== TIE-BREAK SENSITIVITY: {args.reps} hoán vị trong-ngày ===")
    P.log(f"  ngày phân biệt = {len(per_day):,} · giao dịch/ngày: "
          f"median {per_day.median():.0f}, mean {per_day.mean():.1f}, max {per_day.max()}")

    reps = []
    for r in range(args.reps):
        res = one_rep(full_dated, observed_area, 1000 + r, model_names)
        reps.append(res)
        P.log(f"  rep {r+1}/{args.reps}: " + "  ".join(
            f"{k.split('::')[0][:12]}"
            f"{'/' + k.split('::')[1][:4] if '::' in k else ''}"
            f"={v:+.4f}" for k, v in res.items() if "mae" not in k))

    keys = list(reps[0].keys())
    summary = {}
    P.log("\n=== TỔNG HỢP ===")
    P.log(f"  {'đại lượng':38s} {'mean':>9} {'SD':>8} {'min':>9} {'max':>9} {'range':>8}")
    for k in keys:
        v = np.array([r[k] for r in reps])
        summary[k] = dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
                          min=round(float(v.min()), 4), max=round(float(v.max()), 4),
                          range=round(float(v.max() - v.min()), 4))
        P.log(f"  {k:38s} {v.mean():+9.4f} {v.std(ddof=1):8.4f} "
              f"{v.min():+9.4f} {v.max():+9.4f} {v.max()-v.min():8.4f}")

    out = dict(reps=args.reps, models=model_names,
               distinct_days=int(len(per_day)),
               txn_per_day_median=float(per_day.median()),
               txn_per_day_mean=round(float(per_day.mean()), 1),
               txn_per_day_max=int(per_day.max()),
               environment=dict(python=P.platform.python_version(),
                                sklearn=P.sklearn.__version__),
               summary=summary, raw=reps)
    with open(f"{args.out}/tiebreak_sensitivity.json", "w") as f:
        json.dump(out, f, indent=2)
    P.log(f"\nWROTE {args.out}/tiebreak_sensitivity.json")


if __name__ == "__main__":
    main()
