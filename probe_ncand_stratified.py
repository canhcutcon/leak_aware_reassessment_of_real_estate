#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probe_ncand_stratified.py — S2.9 · CONG G2 voi hoan vi PHAN TANG

Tieu chi da ghi TRUOC khi chay: planning/S2_PREREG_2026-08-23.md §S2.9.

Van de cua ban cu (`probe_ncand.py`): hoan vi nhan `n_cand==1` tu do giua MOI du an.
Nhung `n_cand` tuong quan voi do di biet cua du an (Spearman voi so loai phong ngu
= +0,521) ⇒ hoan vi khong phan tang cho phep doi mot du an dong nhat lay mot du an
di biet, lam bien thien null NHO hon thuc te ⇒ p qua nho (PHAN-BAO-THU).

Ban nay hoan vi TRONG KHOI, khoi dinh nghia bang ba bien CAP DU AN:
    so loai phong ngu phan biet · bucket CV cua floorArea · Property Type
Bao ca hai p (khong phan tang / phan tang) de thay chenh lech.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

import sncs_pipeline as P
import cea_only_pipeline as C

RNG = np.random.default_rng(P.SEED)
LOG = []
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--listings", required=True)
    ap.add_argument("--out", default="results_cea_only_S11")
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--price-filter", default="train")
    ap.add_argument("--no-infold", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    infold = not a.no_infold

    ls = pd.read_csv(a.listings, low_memory=False)
    ls["pn"] = ls["projectName"].astype(str).str.strip().str.upper()
    ncand_by_project = ls.groupby("pn").size()
    log(f"=== LISTING === {len(ls)} listing · {ls['pn'].nunique()} project")

    df = C.load_flow(a.data, price_filter=a.price_filter)
    raw = df.copy()
    df = C.build_features(df)
    df["_ridx"] = df.index
    df["pn"] = df["Project Name"].astype(str).str.strip().str.upper()
    df["n_cand"] = df["pn"].map(ncand_by_project).fillna(0).astype(int)

    pop = df[df["_d"].notna() & df["area_observed"]].copy()
    pop = pop.sort_values("_d", kind="mergesort").reset_index(drop=True)
    sp = int(len(pop) * 0.8)
    tr, te = pop.iloc[:sp].copy(), pop.iloc[sp:].copy()
    if infold:
        st = C.fit_stats(raw.loc[tr["_ridx"]])
        keep = ["pn", "n_cand", "_ridx"]
        rtr, rte = raw.loc[tr["_ridx"]].copy(), raw.loc[te["_ridx"]].copy()
        ftr, fte = C.build_features(rtr, st), C.build_features(rte, st)
        for c in keep:
            ftr[c], fte[c] = tr[c].values, te[c].values
        ftr["y"], fte["y"] = rtr["y"].values, rte["y"].values
        tr, te = ftr.reset_index(drop=True), fte.reset_index(drop=True)
    log(f"\n=== POPULATION LISTING_MATCHED N={len(pop)} · train={sp} test={len(te)} "
        f"(price_filter={a.price_filter}, infold={infold}) ===")

    tr, te = C.add_encodings(tr, te)
    preds = {}
    for label, feats in [("cea_only", C.FEATS_CEA), ("enriched", C.FEATS_ENR)]:
        Xa, Xb, ya, yb = C.design(tr, te, feats)
        m = P.models()[P.PRIMARY]; m.fit(Xa, ya)
        preds[label] = m.predict(Xb)
        log(f"  [{label:9s}] R2 toan test = {r2_score(yb, preds[label]):.4f}")
    y, nc, proj = te["y"].values, te["n_cand"].values, te["pn"].values

    def dr2(mask):
        return (r2_score(y[mask], preds["enriched"][mask])
                - r2_score(y[mask], preds["cea_only"][mask]))

    m1, m2 = (nc == 1), (nc >= 2)
    obs = dr2(m2) - dr2(m1)
    log(f"\n=== THONG KE ===\n  dR2(>=2)={dr2(m2):+.4f}  dR2(==1)={dr2(m1):+.4f}  "
        f"T={obs:+.4f}  (n1={m1.sum()}, n2={m2.sum()})")

    # ---------- dac trung CAP DU AN de phan tang ----------
    g = te.groupby("pn")
    prof = pd.DataFrame(dict(
        n_bed_types=g["bedrooms"].nunique(),
        cv_area=g["floorArea"].std(ddof=0) / g["floorArea"].mean(),
        ptype=g["Property Type_e"].agg(lambda s: s.mode().iloc[0] if len(s) else -1),
        n_cand=g["n_cand"].first(), n_rows=g.size()))
    prof["cv_area"] = prof["cv_area"].fillna(0.0)
    rho, prho = spearmanr(prof["n_cand"], prof["n_bed_types"])
    log(f"\n=== CONFOUND ===\n  Spearman(n_cand, so loai phong ngu) = {rho:+.3f} (p={prho:.2g})")

    prof["bed_b"] = pd.cut(prof["n_bed_types"], [-0.1, 1.5, 2.5, 3.5, 99],
                           labels=["1", "2", "3", "4+"])
    prof["cv_b"] = pd.qcut(prof["cv_area"].rank(method="first"), 3,
                           labels=["cv_lo", "cv_mid", "cv_hi"])
    prof["stratum"] = (prof["bed_b"].astype(str) + "|" + prof["cv_b"].astype(str)
                       + "|pt" + prof["ptype"].astype(str))
    log(f"  so khoi phan tang = {prof['stratum'].nunique()} tren {len(prof)} du an")

    projs = pd.Series(proj)
    is1 = prof["n_cand"].eq(1)
    log(f"  du an n_cand==1: {int(is1.sum())}/{len(prof)}")

    def permute_p(stratified):
        cnt, null = 0, []
        by_str = {s: grp.index.to_numpy() for s, grp in prof.groupby("stratum")}
        k1_by_str = {s: int(is1.loc[by_str[s]].sum()) for s in by_str}
        allp = prof.index.to_numpy()
        k_all = int(is1.sum())
        for _ in range(a.B):
            if stratified:
                fake = []
                for s, idx in by_str.items():
                    k = k1_by_str[s]
                    if k:
                        fake.append(RNG.choice(idx, k, replace=False))
                fake1 = set(np.concatenate(fake)) if fake else set()
            else:
                fake1 = set(RNG.choice(allp, k_all, replace=False))
            fm1 = projs.isin(fake1).values
            fm2 = ~fm1
            if fm1.sum() < 30 or fm2.sum() < 30:
                continue
            try:
                t = dr2(fm2) - dr2(fm1)
            except Exception:
                continue
            null.append(t)
            if abs(t) >= abs(obs):
                cnt += 1
        null = np.asarray(null)
        return (cnt + 1) / (len(null) + 1), null

    res = {}
    for tag, strat in [("khong phan tang (ban cu)", False), ("PHAN TANG (S2.9)", True)]:
        p, null = permute_p(strat)
        log(f"\n=== HOAN VI · {tag} ===")
        log(f"  B hop le = {len(null)} · null mean {null.mean():+.4f} SD {null.std():.4f} "
            f"· 95% [{np.percentile(null,2.5):+.4f}, {np.percentile(null,97.5):+.4f}]")
        log(f"  p (hai phia) = {p:.4f}  => {'CO' if p < 0.05 else 'KHONG'} bang chung o 0,05")
        res["stratified" if strat else "unstratified"] = dict(
            B=int(len(null)), p_two_sided=round(float(p), 4),
            null_mean=round(float(null.mean()), 4), null_sd=round(float(null.std()), 4),
            null_ci=[round(float(np.percentile(null, 2.5)), 4),
                     round(float(np.percentile(null, 97.5)), 4)])

    rc1, rc2 = r2_score(y[m1], preds["cea_only"][m1]), r2_score(y[m2], preds["cea_only"][m2])
    log(f"\n=== DOI CHUNG AM ===\n  CEA-only R2: n_cand==1={rc1:.4f} | >=2={rc2:.4f} "
        f"| chenh {rc2-rc1:+.4f}")

    ps = res["stratified"]["p_two_sided"]
    verdict = ("G2 PASS -> detector len §5.7 Results (van KHONG headline)" if ps < 0.05
               else "G2 FAIL -> detector xuong Discussion, dung nguyen van da chot o §0.5")
    log(f"\n=== PHAN QUYET THEO S2_PREREG §S2.9 ===\n  {verdict}")

    (Path(a.out) / "probe_ncand_stratified.json").write_text(json.dumps(dict(
        config=dict(price_filter=a.price_filter, infold=infold, B=a.B),
        N=len(pop), n_test=len(te), statistic_T=round(float(obs), 4),
        delta_r2_ncand_eq1=round(dr2(m1), 4), delta_r2_ncand_ge2=round(dr2(m2), 4),
        spearman_ncand_vs_bedtypes=round(float(rho), 3),
        n_strata=int(prof["stratum"].nunique()), permutation=res,
        negative_control=dict(cea_r2_eq1=round(rc1, 4), cea_r2_ge2=round(rc2, 4)),
        verdict=verdict), indent=2, ensure_ascii=False))
    (Path(a.out) / "probe_ncand_stratified.log").write_text("\n".join(LOG))
    log(f"\nWrote {a.out}/probe_ncand_stratified.json")


if __name__ == "__main__":
    main()
