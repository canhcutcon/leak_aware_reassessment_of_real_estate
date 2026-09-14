#!/usr/bin/env python3
"""
PHEP THU n_cand — thu hep khoang [CEA-only, enriched].

Y tuong: `match_data.py` chon ung vien bang argmin |psf*floorArea - price|.
Dong nao co DUNG 1 ung vien thi `sort_values("score").iloc[0]` KHONG CO GI DE CHON
-> thuoc tinh duoc gan VO DIEU KIEN -> khong ro ri qua co che chon.
Dong co >=2 ung vien -> thuoc tinh duoc chon theo target.

Neu gain tu thuoc tinh listing (dR2 = enriched - CEA-only) NHO tren nhom n_cand==1
va LON tren nhom n_cand>=2, phan chenh do quy cho CO CHE CHON, khong phai tin hieu that.

CANH BAO (bai hoc tu s0_selftest.py): doc do doc bang mat la SAI.
`n_cand` la thuoc tinh CUA DU AN, khong phai cua dong -> moi kiem dinh phai
hoan vi O CAP DU AN, khong duoc hoan vi dong.

Usage:
    .venv310/bin/python probe_ncand.py \
        --data ../random-forest.OLD_BACKUP_20260709/rent_transactions_enriched.csv \
        --listings ../random-forest.OLD_BACKUP_20260709/src/storage/data/rent_df.csv \
        --out results_cea_only
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import sncs_pipeline as P
import cea_only_pipeline as C

RNG = np.random.default_rng(P.SEED)
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--listings", required=True)
    ap.add_argument("--out", default="results_cea_only")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # ---------- n_cand tu file listing goc (dung logic match_data.py) ----------
    ls = pd.read_csv(a.listings, low_memory=False)
    ls["pn"] = ls["projectName"].astype(str).str.strip().str.upper()
    ncand_by_project = ls.groupby("pn").size()
    log(f"=== LISTING ===\n  {len(ls)} listing, {ls['pn'].nunique()} project")

    # ---------- du lieu + feature, y het cea_only_pipeline ----------
    df = C.load_flow(a.data)
    df = C.build_features(df)
    df["pn"] = df["Project Name"].astype(str).str.strip().str.upper()
    df["n_cand"] = df["pn"].map(ncand_by_project).fillna(0).astype(int)

    pop = df[df["_d"].notna() & df["area_observed"]].copy()
    log(f"\n=== POPULATION: LISTING_MATCHED  N = {len(pop)} ===")

    tr, te, sp = P.split_temporal(pop)
    tr, te = C.add_encodings(tr, te)
    log(f"  train={sp}  test={len(te)}")

    # ---------- huan luyen ca hai cau hinh tren TOAN BO train ----------
    preds = {}
    for label, feats in [("cea_only", C.FEATS_CEA), ("enriched", C.FEATS_ENR)]:
        Xa, Xb, ya, yb = C.design(tr, te, feats)
        m = P.models()[P.PRIMARY]
        m.fit(Xa, ya)
        preds[label] = m.predict(Xb)
        log(f"  [{label:9s}] {P.PRIMARY} R2(toan test) = {r2_score(yb, preds[label]):.4f}")
    y = te["y"].values
    nc = te["n_cand"].values
    proj = te["pn"].values

    # ---------- dR2 theo nhom n_cand ----------
    log("\n=== dR2 THEO NHOM n_cand (test set) ===")
    buckets = [("n_cand == 1  (khong co gi de chon)", nc == 1),
               ("n_cand 2-5", (nc >= 2) & (nc <= 5)),
               ("n_cand 6-20", (nc >= 6) & (nc <= 20)),
               ("n_cand >= 21", nc >= 21)]
    rows = []
    log(f"  {'nhom':36s} {'n':>6s} {'CEA-only':>9s} {'enriched':>9s} {'dR2':>8s}")
    for name, mask in buckets:
        if mask.sum() < 30:
            log(f"  {name:36s} {int(mask.sum()):6d}   (bo qua, qua it)")
            continue
        r_c = r2_score(y[mask], preds["cea_only"][mask])
        r_e = r2_score(y[mask], preds["enriched"][mask])
        rows.append(dict(bucket=name, n=int(mask.sum()),
                         r2_cea=round(r_c, 4), r2_enr=round(r_e, 4),
                         delta_r2=round(r_e - r_c, 4)))
        log(f"  {name:36s} {int(mask.sum()):6d} {r_c:9.4f} {r_e:9.4f} {r_e - r_c:+8.4f}")

    # ---------- thong ke kiem dinh: dR2(>=2) - dR2(==1) ----------
    m1, m2 = (nc == 1), (nc >= 2)
    if m1.sum() < 30:
        log("\n  Khong du dong n_cand==1 trong test set de kiem dinh.")
        return

    def dr2(mask):
        return (r2_score(y[mask], preds["enriched"][mask])
                - r2_score(y[mask], preds["cea_only"][mask]))

    obs = dr2(m2) - dr2(m1)
    log(f"\n=== THONG KE ===")
    log(f"  dR2(n_cand>=2) = {dr2(m2):+.4f}")
    log(f"  dR2(n_cand==1) = {dr2(m1):+.4f}")
    log(f"  Thong ke quan sat  T = dR2(>=2) - dR2(==1) = {obs:+.4f}")

    # ---------- HOAN VI O CAP DU AN ----------
    # n_cand la thuoc tinh cua DU AN. Hoan vi = gan lai nhan "n_cand==1" cho
    # mot tap du an ngau nhien co CUNG SO DU AN, roi tinh lai T.
    projs = pd.Series(proj)
    p1 = set(projs[m1].unique())
    all_p = projs.unique()
    k = len(p1)
    log(f"\n=== KIEM DINH HOAN VI CAP DU AN ===")
    log(f"  {k} du an co n_cand==1 / {len(all_p)} du an trong test set")

    B, cnt, null = 5000, 0, []
    for _ in range(B):
        fake1 = set(RNG.choice(all_p, k, replace=False))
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
    p = (cnt + 1) / (len(null) + 1)
    log(f"  B = {len(null)} hoan vi hop le")
    log(f"  null: mean {null.mean():+.4f}  SD {null.std():.4f}  "
        f"khoang 95% [{np.percentile(null,2.5):+.4f}, {np.percentile(null,97.5):+.4f}]")
    log(f"  p (hai phia) = {p:.4f}")
    log(f"  => {'CO' if p < 0.05 else 'KHONG'} bang chung o muc 0.05 rang "
        f"gain tu listing khac nhau giua nhom co/khong co lua chon")

    # ---------- doi chung am: CEA-only co khac nhau giua hai nhom khong ----------
    rc1, rc2 = r2_score(y[m1], preds["cea_only"][m1]), r2_score(y[m2], preds["cea_only"][m2])
    log(f"\n=== DOI CHUNG AM (do confound) ===")
    log(f"  CEA-only R2: n_cand==1 = {rc1:.4f} | n_cand>=2 = {rc2:.4f} | chenh {rc2-rc1:+.4f}")
    log("  (neu chenh nay lon, nhom n_cand==1 von da khac ve ban chat -> T bi nhieu confound)")

    res = dict(population="LISTING_MATCHED", N=len(pop), n_test=len(te),
               model=P.PRIMARY, buckets=rows,
               delta_r2_ncand_ge2=round(dr2(m2), 4),
               delta_r2_ncand_eq1=round(dr2(m1), 4),
               statistic_T=round(float(obs), 4),
               permutation=dict(level="project (cluster)", B=int(len(null)),
                                p_two_sided=round(float(p), 4),
                                null_mean=round(float(null.mean()), 4),
                                null_sd=round(float(null.std()), 4)),
               negative_control=dict(cea_only_r2_ncand_eq1=round(rc1, 4),
                                     cea_only_r2_ncand_ge2=round(rc2, 4)),
               n_test_ncand_eq1=int(m1.sum()), n_test_ncand_ge2=int(m2.sum()),
               caveat=("Du an chi co 1 listing la du an nho/hiem; nhom n_cand==1 "
                       "lech co he thong. Doi chung am o tren do do lech nay."))
    (out / "probe_ncand.json").write_text(json.dumps(res, indent=2))
    (out / "probe_ncand.log").write_text("\n".join(LOG))
    log(f"\nWrote {out/'probe_ncand.json'}")


if __name__ == "__main__":
    main()
