#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
placebo_stratified.py — S2.2 · PLACEBO hoan vi PHAN TANG (E3)

Tieu chi pass/fail da ghi TRUOC: planning/S2_PREREG_2026-08-23.md §S2.2.

Dai luong: dR2 = R2(enriched) - R2(CEA-only), cung test set, RF.
Quan sat that (cau hinh cuoi): +0,3404 tren LISTING_MATCHED.

Hai null, moi cai >= 30 hat giong:
  A (chinh) hoan vi y TRONG CUNG DU AN
  B (phu)   hoan vi y trong (Property Type x district x thang)

Neu null mean ~ 0 -> dR2 do duoc khong sinh ra tu giao thuc uoc luong.
Neu null mean > 0 dang ke -> mot phan dR2 la artifact cua giao thuc.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import r2_score

import sncs_pipeline as P
import cea_only_pipeline as C

LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def fit_delta(tr, te):
    """dR2(enriched - CEA-only) tren cap (tr, te) da co cot y hien hanh."""
    a, b = C.add_encodings(tr.copy(), te.copy())
    out = {}
    for label, feats in [("cea_only", C.FEATS_CEA), ("enriched", C.FEATS_ENR)]:
        Xa, Xb, ya, yb = C.design(a, b, feats)
        m = P.models()[P.PRIMARY]; m.fit(Xa, ya)
        out[label] = r2_score(yb, m.predict(Xb))
    return out["enriched"] - out["cea_only"], out


def permute_within(d, keys, rng):
    """Hoan vi y trong tung khoi xac dinh boi `keys`."""
    d = d.copy()
    y = d["y"].values.copy()
    for _, idx in d.groupby(keys, dropna=False).indices.items():
        if len(idx) > 1:
            y[idx] = rng.permutation(y[idx])
    d["y"] = y
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--out", default="results_cea_only_S11")
    ap.add_argument("--price-filter", default="train")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = C.load_flow(a.data, price_filter=a.price_filter)
    raw = df.copy()
    df = C.build_features(df)
    df["_ridx"] = df.index
    pop = df[df["_d"].notna() & df["area_observed"]].copy()
    pop = pop.sort_values("_d", kind="mergesort").reset_index(drop=True)
    sp = int(len(pop) * 0.8)
    tr, te = pop.iloc[:sp].copy(), pop.iloc[sp:].copy()
    st = C.fit_stats(raw.loc[tr["_ridx"]])
    rtr, rte = raw.loc[tr["_ridx"]].copy(), raw.loc[te["_ridx"]].copy()
    tr, te = C.build_features(rtr, st), C.build_features(rte, st)
    tr["y"], te["y"] = rtr["y"].values, rte["y"].values
    for d, r in ((tr, rtr), (te, rte)):
        d["pn"] = r["Project Name"].astype(str).str.strip().str.upper().values
    tr, te = tr.reset_index(drop=True), te.reset_index(drop=True)
    log(f"=== S2.2 PLACEBO === N={len(pop)} train={len(tr)} test={len(te)} "
        f"(price_filter={a.price_filter}, infold=True)")

    obs, parts = fit_delta(tr, te)
    log(f"\n  QUAN SAT: R2(cea)={parts['cea_only']:.4f}  R2(enr)={parts['enriched']:.4f}  "
        f"dR2={obs:+.4f}")

    nulls = {"A_within_project": ["pn"],
             "B_within_ptype_district_month": ["Property Type_e", "district", "month"]}
    res = {}
    for tag, keys in nulls.items():
        vals = []
        log(f"\n=== NULL {tag} · keys={keys} ===")
        for s in range(a.seeds):
            rng = np.random.default_rng(20260823 + s)
            d, _ = fit_delta(permute_within(tr, keys, rng), permute_within(te, keys, rng))
            vals.append(d)
            if (s + 1) % 5 == 0 or s == 0:
                log(f"  seed {s+1}/{a.seeds}: dR2_null = {d:+.4f}  "
                    f"(chay trung binh {np.mean(vals):+.4f})")
        v = np.asarray(vals)
        lo, hi = np.percentile(v, [2.5, 97.5])
        # effect size: quan sat cach null bao nhieu do lech chuan
        z = (obs - v.mean()) / v.std(ddof=1) if v.std(ddof=1) > 0 else float("inf")
        p_emp = (np.sum(v >= obs) + 1) / (len(v) + 1)
        log(f"  -> null mean {v.mean():+.4f}  SD {v.std(ddof=1):.4f}  "
            f"95% [{lo:+.4f}, {hi:+.4f}]  |  quan sat {obs:+.4f}  z={z:.1f}  p<={p_emp:.4f}")
        if abs(v.mean()) <= 0.02 and (obs < lo or obs > hi):
            verdict = "PASS — null quanh 0 va quan sat nam ngoai KTC null"
        elif v.mean() > 0.05:
            verdict = "FAIL — null mean > +0,05: mot phan dR2 la artifact cua giao thuc"
        else:
            verdict = "XAM — bao ca hai so, thu hep claim"
        log(f"  => {verdict}")
        res[tag] = dict(seeds=a.seeds, null_mean=round(float(v.mean()), 4),
                        null_sd=round(float(v.std(ddof=1)), 4),
                        null_ci=[round(float(lo), 4), round(float(hi), 4)],
                        observed=round(float(obs), 4), z=round(float(z), 2),
                        p_le=round(float(p_emp), 4), verdict=verdict,
                        raw=[round(float(x), 4) for x in v])

    (out / "placebo_stratified.json").write_text(json.dumps(
        dict(observed_delta_r2=round(float(obs), 4), parts={k: round(v, 4) for k, v in parts.items()},
             nulls=res), indent=2, ensure_ascii=False))
    (out / "placebo_stratified.log").write_text("\n".join(LOG))
    log(f"\nWrote {out}/placebo_stratified.json")


if __name__ == "__main__":
    main()
