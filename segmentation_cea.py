#!/usr/bin/env python3
"""
SEGMENTATION tren feature set CEA-only.

Ly do phai dung lai: `sncs_pipeline.NONPRICE_CLUSTER` =
    ["floorArea", "bedrooms", "bathrooms", "floor_num", "Property Type_e", "region_e"]
-> floorArea, bedrooms, bathrooms, region DEU den tu listing, va deu duoc chon
bang argmin |psf*floorArea - price|. Ket qua am ve segmentation trong ban thao
dung tren cac cum DUOC DINH NGHIA BANG THUOC TINH CHON THEO TARGET.

Bo covariate CEA-only con lai de dinh nghia phan khuc (deployment-time, doc lap target):
    floor_num, Property Type_e, district (suy tu postal sector)

Phuong phap giu nguyen sncs_pipeline.segmentation: K-means fit tren TRAIN,
predict tren TEST; model phan khuc dung CUNG cau hinh voi global; paired bootstrap.

Usage:
    .venv310/bin/python segmentation_cea.py \
        --data ../random-forest.OLD_BACKUP_20260709/rent_transactions_enriched.csv \
        --out results_cea_only
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import sncs_pipeline as P
import cea_only_pipeline as C

SEED = P.SEED
LOG = []

# Covariate dinh nghia phan khuc — CHI truong CEA goc.
CLUSTER_CEA = ["floor_num", "Property Type_e", "district"]


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results_cea_only")
    ap.add_argument("--price-filter", default="global", choices=["global", "train"])
    ap.add_argument("--infold", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    df = C.load_flow(a.data, price_filter=a.price_filter)
    raw = df.copy()
    df = C.build_features(df)
    df["_ridx"] = df.index
    pop = df[df["_d"].notna()].copy()
    log(f"  S1.1 config: price_filter={a.price_filter}  infold={a.infold}")
    log(f"\n=== POPULATION: FULL_DATED  N = {len(pop)} ===")
    log(f"  Cluster covariates (CEA-only): {CLUSTER_CEA}")

    tr, te, sp = P.split_temporal(pop)
    if a.infold:                                   # S1.1 — thong ke chi tu train fold
        rtr, rte = raw.loc[tr["_ridx"]].copy(), raw.loc[te["_ridx"]].copy()
        st = C.fit_stats(rtr)
        ftr, fte = C.build_features(rtr, st), C.build_features(rte, st)
        ftr["y"], fte["y"] = rtr["y"].values, rte["y"].values
        tr, te = ftr.reset_index(drop=True), fte.reset_index(drop=True)
    tr, te = C.add_encodings(tr, te)
    Xa, Xb, ya, yb = C.design(tr, te, C.FEATS_CEA)
    log(f"  train={sp}  test={len(te)}")

    # --- global ---
    preds = {}
    log("\n=== GLOBAL (CEA-only feature set) ===")
    for nm, m in P.models().items():
        m.fit(Xa, ya)
        preds[nm] = m.predict(Xb)
        log(f"  {nm:14s} R2 = {r2_score(yb, preds[nm]):.4f}")

    # --- cum tren covariate CEA ---
    sc = StandardScaler().fit(tr[CLUSTER_CEA].values)
    lab = {}
    for k in [2, 3, 4, 5]:
        km = KMeans(k, n_init=10, random_state=SEED).fit(sc.transform(tr[CLUSTER_CEA].values))
        la, lb = km.labels_, km.predict(sc.transform(te[CLUSTER_CEA].values))
        order = pd.Series(ya).groupby(la).mean().sort_values().index.tolist()
        rm = {c: i for i, c in enumerate(order)}
        lab[k] = (np.array([rm[x] for x in la]), np.array([rm[x] for x in lb]))
        sizes = np.bincount(lab[k][0], minlength=k)
        log(f"  K={k}: kich thuoc cum (train) = {sizes.tolist()}")

    def hybrid(model_name, k):
        la, lb = lab[k]
        pred = preds[model_name].copy()
        per = {}
        for c in range(k):
            itr, ite = (la == c), (lb == c)
            if itr.sum() < 80 or ite.sum() == 0:
                continue
            m = P.models()[model_name]        # CUNG cau hinh voi global
            m.fit(Xa[itr], ya[itr])
            pred[ite] = m.predict(Xb[ite])
            per[c] = float(r2_score(yb[ite], pred[ite]))
        return pred, per

    # --- Bang tuong duong tab:cluster_performance (K=3, 4 estimator) ---
    log("\n=== K=3, moi estimator (tuong duong tab:cluster_performance) ===")
    t3 = []
    for nm in P.MNAMES:
        pred, per = hybrid(nm, 3)
        gR, hR = float(r2_score(yb, preds[nm])), float(r2_score(yb, pred))
        _, dlo, dhi = P.paired_boot_delta_r2(yb, pred, preds[nm], n=2000)
        t3.append(dict(model=nm, per_segment={str(c): round(v, 3) for c, v in per.items()},
                       global_r2=round(gR, 4), hybrid_r2=round(hR, 4),
                       delta=round(hR - gR, 4),
                       ci_lo=round(dlo, 4), ci_hi=round(dhi, 4)))
        log(f"  {nm:14s} global={gR:.4f} hybrid={hR:.4f} d={hR-gR:+.4f} "
            f"paired CI [{dlo:+.4f}, {dhi:+.4f}]")

    # --- Bang tuong duong tab:clustering_comparison (RF, K=2..5) ---
    log(f"\n=== {P.PRIMARY}, K=2..5 (tuong duong tab:clustering_comparison) ===")
    gR = float(r2_score(yb, preds[P.PRIMARY]))
    t5 = [dict(strategy="No Clustering (Global)", r2=round(gR, 4),
               delta=None, ci_lo=None, ci_hi=None)]
    log(f"  Global                R2={gR:.4f}")
    for k in [2, 3, 4, 5]:
        pred, _ = hybrid(P.PRIMARY, k)
        hR = float(r2_score(yb, pred))
        _, dlo, dhi = P.paired_boot_delta_r2(yb, pred, preds[P.PRIMARY], n=2000)
        t5.append(dict(strategy=f"{k} Clusters", r2=round(hR, 4),
                       delta=round(hR - gR, 4),
                       ci_lo=round(dlo, 4), ci_hi=round(dhi, 4)))
        log(f"  {k} Clusters           R2={hR:.4f}  d={hR-gR:+.4f}  "
            f"paired CI [{dlo:+.4f}, {dhi:+.4f}]")

    # --- PHAN HOACH TRUC TIEP (khong K-means) ---------------------------------
    # K-means tren 3 covariate hon hop (1 lien tuc + 2 categorical-ma-hoa-so) la
    # khong hop ly: khoang cach Euclid giua ma district D01 va D28 khong co nghia,
    # va no sinh cum suy bien (xem kich thuoc cum o tren). Phan hoach truc tiep
    # theo bien categorical la phep thu dung dan hon — va la cai mot he thong
    # trien khai that su se dung.
    log("\n=== PHAN HOACH TRUC TIEP (thay cho K-means) ===")
    direct = []
    for name, col in [("Property Type", "Property Type_e"), ("District", "district")]:
        la, lb = tr[col].values, te[col].values
        pred = preds[P.PRIMARY].copy()
        nseg = 0
        for c in np.unique(la):
            itr, ite = (la == c), (lb == c)
            if itr.sum() < 80 or ite.sum() == 0:
                continue
            m = P.models()[P.PRIMARY]
            m.fit(Xa[itr], ya[itr])
            pred[ite] = m.predict(Xb[ite])
            nseg += 1
        hR = float(r2_score(yb, pred))
        _, dlo, dhi = P.paired_boot_delta_r2(yb, pred, preds[P.PRIMARY], n=2000)
        direct.append(dict(partition=name, n_segments_fitted=nseg,
                           r2=round(hR, 4), delta=round(hR - gR, 4),
                           ci_lo=round(dlo, 4), ci_hi=round(dhi, 4)))
        log(f"  {name:16s} ({nseg} phan khuc)  R2={hR:.4f}  d={hR-gR:+.4f}  "
            f"paired CI [{dlo:+.4f}, {dhi:+.4f}]")

    res = dict(population="FULL_DATED", N=len(pop), n_train=sp, n_test=len(te),
               feature_set="CEA-only", n_features=len(C.FEATS_CEA),
               cluster_covariates=CLUSTER_CEA,
               capacity="identical to global model",
               note=("Ban thao dung NONPRICE_CLUSTER gom floorArea/bedrooms/bathrooms/region "
                     "— deu tu listing va deu duoc chon theo target. Bang nay thay the."),
               k3_by_estimator=t3, rf_by_k=t5, direct_partition=direct,
               kmeans_caveat=("K-means tren CLUSTER_CEA sinh cum suy bien tu K=3 "
                              "(mot cum 3 dong); khong gian covariate CEA qua mong "
                              "va hai trong ba bien la categorical ma hoa so. "
                              "Dung bang direct_partition lam ket qua chinh."))
    (out / "segmentation_cea.json").write_text(json.dumps(res, indent=2))
    (out / "segmentation_cea.log").write_text("\n".join(LOG))
    log(f"\nWrote {out/'segmentation_cea.json'}")


if __name__ == "__main__":
    main()
