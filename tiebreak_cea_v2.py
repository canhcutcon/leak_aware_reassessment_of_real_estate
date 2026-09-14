#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tiebreak_cea_v2.py — S1.2: SÀN NHIỄU đo lại trên CẤU HÌNH CUỐI

Vì sao phải làm lại: sàn 0,010 trong bản thảo đo trên cấu hình **enriched + khoá
bẩn** đã bị bỏ. Không dùng lại được cho bất kỳ phát biểu nào về CEA-only.

Ba sửa lỗi so với `tiebreak_sensitivity.py`:
  1. **Random Forest có mặt.** Bản cũ chỉ chạy LightGBM + XGBoost, trong khi RF là
     estimator của MỌI kết luận segmentation ⇒ `tab:tiebreak` không phủ được chúng.
  2. **Cấu hình cuối** — bộ đặc trưng CEA-only, impute in-fold, lọc giá Eq.(1) fit
     trên train (S1.1).
  3. **≥100 hoán vị** thay vì 10, báo mean ± SD ± quantile 2,5/97,5 ± range.

Sàn nhiễu = độ tán của một đại lượng dưới các thứ tự trong-ngày khác nhau. Mọi
hiệu ứng nhỏ hơn sàn KHÔNG được phát biểu là phân giải được.
"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

import sncs_pipeline as P
import cea_only_pipeline as C

CLUSTER_CEA = ["floor_num", "Property Type_e", "district"]


def shuffle_within_date(pop, seed):
    rng = np.random.default_rng(seed)
    p = pop.copy()
    p["_tb"] = rng.random(len(p))
    return p.sort_values(["_d", "_tb"], kind="mergesort").reset_index(drop=True)


def one_rep(raw_pop, seed, model_names, infold):
    out = {}
    pop = shuffle_within_date(raw_pop, seed)
    sp = int(len(pop) * 0.8)
    tr_raw, te_raw = pop.iloc[:sp].copy(), pop.iloc[sp:].copy()
    st = C.fit_stats(tr_raw) if infold else C.fit_stats(pop)
    tr, te = C.build_features(tr_raw, st), C.build_features(te_raw, st)
    tr["y"], te["y"] = tr_raw["y"].values, te_raw["y"].values
    tr, te = C.add_encodings(tr, te)
    Xa, Xb, ya, yb = C.design(tr, te, C.FEATS_CEA)

    preds = {}
    for nm in model_names:
        m = P.models()[nm]
        m.fit(Xa, ya)
        preds[nm] = m.predict(Xb)
        out[f"global::{nm}"] = float(r2_score(yb, preds[nm]))

    sc = StandardScaler().fit(tr[CLUSTER_CEA].values)
    for k in (2, 3):
        km = KMeans(k, n_init=10, random_state=P.SEED).fit(sc.transform(tr[CLUSTER_CEA].values))
        la, lb = km.labels_, km.predict(sc.transform(te[CLUSTER_CEA].values))
        order = pd.Series(ya).groupby(la).mean().sort_values().index.tolist()
        rm = {c: i for i, c in enumerate(order)}
        la = np.array([rm[x] for x in la]); lb = np.array([rm[x] for x in lb])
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
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--models", default="Random Forest,LightGBM,XGBoost")
    ap.add_argument("--price-filter", default="train", choices=["global", "train"])
    ap.add_argument("--no-infold", action="store_true")
    ap.add_argument("--out", default="results_cea_only_S11")
    a = ap.parse_args()
    names = [m.strip() for m in a.models.split(",")]
    infold = not a.no_infold

    df = C.load_flow(a.data, price_filter=a.price_filter)
    pop = df[df["_d"].notna()].copy()
    per_day = pop.groupby(pop["_d"].dt.date).size()
    print(f"=== S1.2 · TIE-BREAK, CẤU HÌNH CUỐI (CEA-only, price_filter={a.price_filter}, "
          f"infold={infold}) ===")
    print(f"  N = {len(pop):,} · ngày phân biệt = {len(per_day):,} · "
          f"giao dịch/ngày: median {per_day.median():.0f} mean {per_day.mean():.1f} "
          f"max {per_day.max()}")
    print(f"  models = {names} · reps = {a.reps}\n")

    reps = []
    for r in range(a.reps):
        res = one_rep(pop, 1000 + r, names, infold)
        reps.append(res)
        if (r + 1) % 5 == 0 or r == 0:
            print(f"  rep {r+1}/{a.reps}  " + "  ".join(
                f"{k.replace('::','/')}={v:+.4f}" for k, v in res.items()))

    print(f"\n{'đại lượng':34s} {'mean':>9} {'SD':>8} {'q2.5':>9} {'q97.5':>9} "
          f"{'min':>9} {'max':>9} {'range':>8}")
    summary = {}
    for k in reps[0]:
        v = np.array([r[k] for r in reps])
        summary[k] = dict(mean=round(float(v.mean()), 4), sd=round(float(v.std(ddof=1)), 4),
                          q2_5=round(float(np.percentile(v, 2.5)), 4),
                          q97_5=round(float(np.percentile(v, 97.5)), 4),
                          min=round(float(v.min()), 4), max=round(float(v.max()), 4),
                          range=round(float(v.max() - v.min()), 4))
        s = summary[k]
        print(f"{k:34s} {s['mean']:+9.4f} {s['sd']:8.4f} {s['q2_5']:+9.4f} "
              f"{s['q97_5']:+9.4f} {s['min']:+9.4f} {s['max']:+9.4f} {s['range']:8.4f}")

    floor = max(summary[k]["range"] for k in summary if k.startswith("global::"))
    print(f"\n  SÀN NHIỄU (range lớn nhất của R² toàn cục qua {a.reps} thứ tự) = {floor:.4f}")
    print("  ⇒ mọi ΔR² có |giá trị| dưới sàn này KHÔNG được gọi là phân giải được.")

    from pathlib import Path
    o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    (o / "tiebreak_cea_v2.json").write_text(json.dumps(
        dict(reps=a.reps, models=names, price_filter=a.price_filter, infold=infold,
             N=len(pop), distinct_days=int(len(per_day)),
             txn_per_day_median=float(per_day.median()),
             noise_floor_global_range=round(float(floor), 4),
             summary=summary, raw=reps), indent=2, ensure_ascii=False))
    print(f"\n  → {o}/tiebreak_cea_v2.json")


if __name__ == "__main__":
    main()
