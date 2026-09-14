#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
u2_u7_metrics.py — U2 (TOST equivalence cho san nhieu) + U7 (chuan do luong AVM)

U2. San nhieu 0,010 cua ban thao cu bi chon TUY Y. Cach xu dung: bien no thanh mot
    BIEN CONG BO TRUOC roi kiem TUONG DUONG (TOST) voi bien do. Neu KTC 90% cua
    dR2 nam tron trong [-0.010, +0.010] thi phat bieu duoc "tuong duong voi khong"
    — manh hon "khong phan giai duoc", va la mot phat bieu co the SAI.

U7. Ba thieu sot ve do luong ma phan bien nham:
    (a) PPE10 / PPE20 — chuan cua nganh AVM, khong phai R2/MAE;
    (b) hedonic baseline co FIXED EFFECT (district + property type), thay linear tho;
    (c) sai so tach theo district / property type — de doan cong bang o §Discussion.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import sncs_pipeline as P
import cea_only_pipeline as C

LOG=[]
def log(*a):
    s=" ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def tost(vals, margin):
    """TOST mot mau: H0 |mu| >= margin. Tra (p, ket luan) — p la max cua hai p mot phia."""
    v=np.asarray(vals,float); n=len(v); m=v.mean(); se=v.std(ddof=1)/np.sqrt(n)
    t_lo=(m-(-margin))/se; t_hi=(m-margin)/se
    p_lo=stats.t.sf(t_lo, n-1)          # H0: mu <= -margin
    p_hi=stats.t.cdf(t_hi, n-1)         # H0: mu >= +margin
    p=max(p_lo,p_hi)
    ci=stats.t.interval(0.90, n-1, loc=m, scale=se)   # KTC 90% <=> TOST alpha 0.05
    return dict(mean=round(float(m),5), sd=round(float(v.std(ddof=1)),5), n=int(n),
                ci90=[round(float(ci[0]),5), round(float(ci[1]),5)],
                margin=margin, p_tost=round(float(p),4),
                equivalent=bool(p<0.05))


def ppe(y_sgd, p_sgd, tol):
    return float(np.mean(np.abs(p_sgd-y_sgd)/np.clip(y_sgd,1,None) <= tol)*100)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tiebreak", default="results_cea_only_S11/tiebreak_cea_v2.json")
    ap.add_argument("--margin", type=float, default=0.010,
                    help="bien tuong duong CONG BO TRUOC (san nhieu cua ban thao cu)")
    ap.add_argument("--out", default="results_cea_only_S11")
    a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R={}

    # ---------------- U2 ----------------
    log("="*78); log("U2 — TOST equivalence, bien cong bo truoc = +-%.3f" % a.margin); log("="*78)
    tb=json.load(open(a.tiebreak))
    reps=tb["raw"]
    R["u2_tost"]={}
    log(f"  {'dai luong':34s} {'mean':>9} {'KTC 90%':>22} {'p_TOST':>8}  ket luan")
    for k in reps[0]:
        if not k.startswith("delta_"): continue
        r=tost([x[k] for x in reps], a.margin)
        R["u2_tost"][k]=r
        log(f"  {k:34s} {r['mean']:+9.5f} [{r['ci90'][0]:+.5f},{r['ci90'][1]:+.5f}] "
            f"{r['p_tost']:8.4f}  {'TUONG DUONG voi 0' if r['equivalent'] else 'KHONG ket luan duoc tuong duong'}")

    # ---------------- U7 ----------------
    log(""); log("="*78); log("U7 — PPE10/PPE20, hedonic co fixed effect, sai so theo phan khuc"); log("="*78)
    df=C.load_flow(a.data, price_filter="train")
    raw=df.copy(); df=C.build_features(df); df["_ridx"]=df.index
    for popname, mask in [("FULL_DATED", df["_d"].notna()),
                          ("LISTING_MATCHED", df["_d"].notna() & df["area_observed"])]:
        pop=df[mask].sort_values("_d", kind="mergesort").reset_index(drop=True)
        sp=int(len(pop)*0.8)
        rtr,rte=raw.loc[pop.iloc[:sp]["_ridx"]].copy(), raw.loc[pop.iloc[sp:]["_ridx"]].copy()
        st=C.fit_stats(rtr)
        tr,te=C.build_features(rtr,st), C.build_features(rte,st)
        tr["y"],te["y"]=rtr["y"].values, rte["y"].values
        tr,te=tr.reset_index(drop=True), te.reset_index(drop=True)
        tr,te=C.add_encodings(tr,te)
        Xa,Xb,ya,yb=C.design(tr,te,C.FEATS_CEA)
        m=P.models()[P.PRIMARY]; m.fit(Xa,ya); pr=m.predict(Xb)
        sm=P.duan_smearing_oof(lambda: P.models()[P.PRIMARY], Xa, ya)
        y_sgd=np.expm1(yb); p_sgd=np.expm1(pr); p_sm=sm*np.exp(pr)-1
        row=dict(N=len(pop), n_test=len(yb),
                 r2_log=round(float(r2_score(yb,pr)),4),
                 r2_price=round(float(r2_score(y_sgd,p_sgd)),4),
                 mae_sgd=round(float(np.mean(np.abs(y_sgd-p_sgd))),0),
                 ppe10=round(ppe(y_sgd,p_sgd,0.10),1), ppe20=round(ppe(y_sgd,p_sgd,0.20),1),
                 ppe10_smeared=round(ppe(y_sgd,p_sm,0.10),1),
                 ppe20_smeared=round(ppe(y_sgd,p_sm,0.20),1))
        log(f"\n  --- {popname} (N={len(pop):,}, test={len(yb):,}) · {P.PRIMARY}, CEA-only ---")
        log(f"    R2(log)={row['r2_log']:.4f}  R2(gia)={row['r2_price']:.4f}  "
            f"MAE=${row['mae_sgd']:,.0f}")
        log(f"    PPE10={row['ppe10']:.1f}%  PPE20={row['ppe20']:.1f}%   "
            f"(sau smearing: {row['ppe10_smeared']:.1f}% / {row['ppe20_smeared']:.1f}%)")

        # (b) hedonic co fixed effect
        base_num=["floor_num","year","msin","mcos","days"]
        if popname=="LISTING_MATCHED":
            base_num=["floorArea","bedrooms","bathrooms"]+base_num
        d_tr=pd.get_dummies(tr[["district","Property Type"]].astype(str), drop_first=True)
        d_te=pd.get_dummies(te[["district","Property Type"]].astype(str), drop_first=True)
        d_te=d_te.reindex(columns=d_tr.columns, fill_value=0)
        Ha=np.hstack([tr[base_num].values.astype(float), d_tr.values.astype(float)])
        Hb=np.hstack([te[base_num].values.astype(float), d_te.values.astype(float)])
        lin_fe=LinearRegression().fit(Ha,ya); pfe=lin_fe.predict(Hb)
        lin_raw=LinearRegression().fit(tr[base_num].values.astype(float),ya)
        praw=lin_raw.predict(te[base_num].values.astype(float))
        row.update(hedonic_raw_r2=round(float(r2_score(yb,praw)),4),
                   hedonic_fe_r2=round(float(r2_score(yb,pfe)),4),
                   hedonic_fe_n_dummies=int(d_tr.shape[1]))
        log(f"    hedonic tho R2={row['hedonic_raw_r2']:.4f}  ->  "
            f"co fixed effect ({row['hedonic_fe_n_dummies']} dummy) R2={row['hedonic_fe_r2']:.4f}")

        # (c) sai so theo phan khuc
        err=pd.DataFrame(dict(district=te["district"].astype(str).values,
                              ptype=te["Property Type"].astype(str).values,
                              y=y_sgd, p=p_sgd))
        # D2 31/08: ghi vector y_test/y_pred ra dia. Truoc day KHONG luu, nen moi so
        # cua §5.7 chi kiem duoc bang cach fit lai — "phai tin" chu khong "kiem duoc"
        # (00_STATUS.md:225-228). Ghi ca ban raw va ban smeared de nguoi doc tu tinh
        # lai duoc PPE/MAPE va tu do CHIEU cua hieu chinh smearing tren MAPE, thu ma
        # §6.4 dang khai la "chay cung mot chieu" NHUNG chua do cho MAPE.
        np.savez_compressed(out/f"u7_vectors_{popname}.npz",
                            y_log=yb, pred_log=pr, y_sgd=y_sgd,
                            pred_sgd=p_sgd, pred_smeared=p_sm,
                            smearing_factor=np.array([sm]))
        err["ape"]=np.abs(err.p-err.y)/np.clip(err.y,1,None)*100
        err["ae"]=np.abs(err.p-err.y)
        by_pt=(err.groupby("ptype").agg(n=("y","size"), mae=("ae","mean"),
               mape=("ape","mean"), median_rent=("y","median")).sort_values("n", ascending=False))
        log("    sai so theo property type:")
        for k,v in by_pt.iterrows():
            log(f"      {k[:26]:26s} n={int(v['n']):5d}  MAE=${v['mae']:7,.0f}  "
                f"MAPE={v['mape']:5.1f}%  trung vi gia ${v['median_rent']:,.0f}")
        by_d=(err.groupby("district").agg(n=("y","size"), mae=("ae","mean"), mape=("ape","mean"))
              .query("n >= 50").sort_values("mape"))
        log(f"    district (n>=50): tot nhat {by_d.index[0]} MAPE={by_d.iloc[0]['mape']:.1f}% · "
            f"te nhat {by_d.index[-1]} MAPE={by_d.iloc[-1]['mape']:.1f}%")
        # quintile gia — doan cong bang U4
        q=pd.qcut(err.y, 5, labels=[f"Q{i}" for i in range(1,6)])
        by_q=err.groupby(q, observed=True).agg(n=("y","size"), mape=("ape","mean"),
                                               mae=("ae","mean"))
        log("    theo ngu phan vi gia (U4 — doan cong bang):")
        for k,v in by_q.iterrows():
            log(f"      {k}  n={int(v['n']):5d}  MAE=${v['mae']:7,.0f}  MAPE={v['mape']:5.1f}%")
        row["by_property_type"]=by_pt.round(1).reset_index().to_dict("records")
        row["by_price_quintile"]=by_q.round(1).reset_index().astype({q.name or 'y':str}, errors='ignore').to_dict("records")
        row["district_best_worst"]=dict(best=str(by_d.index[0]), best_mape=round(float(by_d.iloc[0]["mape"]),1),
                                        worst=str(by_d.index[-1]), worst_mape=round(float(by_d.iloc[-1]["mape"]),1))
        R.setdefault("u7", {})[popname]=row

    (out/"u2_u7_metrics.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=str))
    (out/"u2_u7_metrics.log").write_text("\n".join(LOG))
    log(f"\nWrote {out}/u2_u7_metrics.json")


if __name__=="__main__":
    main()
