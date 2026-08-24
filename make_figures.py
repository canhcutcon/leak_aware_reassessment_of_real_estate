#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py — sinh TOÀN BỘ hình dùng trong bản thảo từ cùng một pipeline.

Trước đây chỉ 1/6 hình có script sinh; các hình còn lại là file tĩnh, trong đó
`log_predictions_XGBoost.png` và hai hình phân phối mang mốc thời gian TRƯỚC khi
sửa leakage. Script này khép lại lỗ hổng đó, nên câu cam kết Code Availability
("regenerates every table and figure") mới đúng.

Hình sinh ra (ghi vào ../SN_Computer_Science_2026/Figure/):
  fig_price_distribution_raw.png     phân phối giá thô
  fig_price_distribution_log.png     phân phối sau log1p
  fig_cluster_validation.png         4 panel: WCSS / Silhouette / Davies-Bouldin / Calinski-Harabasz
  fig_feature_importance_RF.png      tầm quan trọng đặc trưng, Random Forest, RUNG M1
                                     (giữ đặc trưng enrichment — KHÔNG phải leak-free)
  fig_predictions_RF.png             dự đoán vs thực tế + phân tích phần dư, Random Forest
  fig_rent_bands_scatter.png         giá vs diện tích theo RULE-BASED RENT BANDS
                                     (ngưỡng thủ công — KHÔNG phải kết quả K-means)

Usage:
    python make_figures.py --data rent_transactions_enriched.csv \
        --manifest results/manifest.json --out ../SN_Computer_Science_2026/Figure
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import skew
from sklearn.metrics import r2_score

import sncs_pipeline as P

SQFT_TO_SQM = 0.092903
DPI = 200
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25,
                     "figure.autolayout": True})


def fig_distributions(df, out):
    price = df["price"].values
    logp = np.log1p(price)
    for arr, name, title, xlab in [
        (price, "fig_price_distribution_raw.png",
         f"Monthly rent (skewness = {skew(price):.2f})", "Monthly rent (SGD)"),
        (logp, "fig_price_distribution_log.png",
         f"log(1 + monthly rent) (skewness = {skew(logp):.2f})", "log(1 + rent)")]:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
        ax.hist(arr, bins=80, color="#2E86C1", alpha=0.85, edgecolor="none")
        ax.set_xlabel(xlab)
        ax.set_ylabel("Transactions")
        ax.set_title(title)
        fig.savefig(os.path.join(out, name), dpi=DPI)
        plt.close(fig)
        P.log(f"  wrote {name}  (skewness {skew(arr):.3f})")
    return float(skew(price)), float(skew(logp))


def fig_cluster_validation(M, out):
    rows = M["tab_cluster_validation"]["rows"]
    kb = M["tab_cluster_validation"]["k_silhouette_max"]
    K = [r["K"] for r in rows]
    panels = [("wcss", "Within-cluster sum of squares", "lower is better"),
              ("silhouette", "Silhouette score", "higher is better"),
              ("davies_bouldin", "Davies--Bouldin index", "lower is better"),
              ("calinski_harabasz", "Calinski--Harabasz index", "higher is better")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    for ax, (key, title, note) in zip(axes.ravel(), panels):
        v = [r[key] for r in rows]
        ax.plot(K, v, "o-", color="#2E86C1", lw=1.8, ms=5)
        if key == "silhouette":
            i = K.index(kb)
            ax.plot([kb], [v[i]], "o", ms=11, mfc="none", mec="#C0392B", mew=2)
            ax.annotate(f"K={kb}", (kb, v[i]), textcoords="offset points",
                        xytext=(8, 8), color="#C0392B", fontweight="bold")
        ax.set_xlabel("Number of clusters K")
        ax.set_title(f"{title}\n({note})", fontsize=9)
    fig.suptitle(f"Cluster-validity criteria, K-means on log rent "
                 f"(N = {M['tab_cluster_validation']['N']:,}); "
                 f"silhouette is maximised at K = {kb}", fontsize=10)
    fig.savefig(os.path.join(out, "fig_cluster_validation.png"), dpi=DPI)
    plt.close(fig)
    P.log(f"  wrote fig_cluster_validation.png  (silhouette max at K={kb})")


def fig_importance(M, out, top=15):
    fi = M.get("feature_importance", [])[:top]
    if not fi:
        P.log("  [skip] no feature_importance in manifest")
        return
    names = [r["feature"] for r in fi][::-1]
    vals = [100 * r["importance"] for r in fi][::-1]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.barh(names, vals, color="#2E86C1", alpha=0.9)
    ax.set_xlabel("Share of total importance (%)")
    ax.set_title(f"Feature importance, rung M1 (enrichment retained) — "
                 f"{M.get('primary_model', P.PRIMARY)}\n"
                 f"top {top} features account for {sum(vals):.1f}% of total importance",
                 fontsize=10)
    for i, v in enumerate(vals):
        ax.text(v + 0.15, i, f"{v:.1f}", va="center", fontsize=8)
    ax.grid(axis="y", alpha=0)
    fig.savefig(os.path.join(out, "fig_feature_importance_RF.png"), dpi=DPI)
    plt.close(fig)
    P.log(f"  wrote fig_feature_importance_RF.png  ({M['primary_model']})")


def fig_predictions(df, M, out):
    """Dự đoán vs thực tế + phần dư, mô hình headline = RUNG M1 của thang quy trách nhiệm.

    KHONG dan nhan "leak-free": cấu hình này giữ nguyên đặc trưng nhập từ bước ghép
    theo target, tức trần đã nhiễm (R^2 ~ 0,84). Nhãn cũ mâu thuẫn với chính kết luận
    của bài. Sửa 24/08/2026.
    """
    pop = df[df["_d"].notna() & df["area_observed"]].copy()
    tr, te, sp = P.split_temporal(pop)
    Xa, Xb, ya, yb = P.design_matrices(tr, te)
    m = P.models()[P.PRIMARY]
    m.fit(Xa, ya)
    p = m.predict(Xb)
    r2 = r2_score(yb, p)
    resid = yb - p
    y_sgd, p_sgd = np.expm1(yb), np.expm1(p)
    mae = float(np.mean(np.abs(y_sgd - p_sgd)))

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))
    ax = axes[0]
    ax.scatter(yb, p, s=5, alpha=0.18, c="#2E86C1", edgecolors="none")
    lim = [min(yb.min(), p.min()), max(yb.max(), p.max())]
    ax.plot(lim, lim, "--", c="#C0392B", lw=1.2)
    ax.set_xlabel("Observed log(1 + rent)")
    ax.set_ylabel("Predicted log(1 + rent)")
    ax.set_title(f"Predicted vs observed\n$R^2$ = {r2:.3f}, MAE = \\${mae:,.0f}/month", fontsize=9)

    ax = axes[1]
    ax.scatter(p, resid, s=5, alpha=0.18, c="#28B463", edgecolors="none")
    ax.axhline(0, ls="--", c="#C0392B", lw=1.2)
    ax.set_xlabel("Predicted log(1 + rent)")
    ax.set_ylabel("Residual")
    ax.set_title(f"Residuals vs fitted\nmean = {resid.mean():+.4f}, SD = {resid.std(ddof=1):.4f}",
                 fontsize=9)

    ax = axes[2]
    ax.hist(resid, bins=60, color="#E67E22", alpha=0.85, edgecolor="none")
    ax.axvline(0, ls="--", c="#C0392B", lw=1.2)
    ax.set_xlabel("Residual")
    ax.set_ylabel("Transactions")
    ax.set_title(f"Residual distribution\nskewness = {skew(resid):.2f}", fontsize=9)

    fig.suptitle(f"{P.PRIMARY}, rung M1 (enrichment features retained), strict temporal "
                 f"hold-out on the "
                 f"observed-floor-area subset (N = {len(pop):,}; test n = {len(te):,})",
                 fontsize=10)
    fig.savefig(os.path.join(out, "fig_predictions_RF.png"), dpi=DPI)
    plt.close(fig)
    P.log(f"  wrote fig_predictions_RF.png  (R2={r2:.4f}, MAE=${mae:,.0f})")
    return dict(r2=round(float(r2), 4), mae_sgd=round(mae, 0),
                resid_mean=round(float(resid.mean()), 4),
                resid_sd=round(float(resid.std(ddof=1)), 4),
                resid_skew=round(float(skew(resid)), 3), n_test=int(len(te)))


def fig_rent_bands(df, M, out):
    """Giá vs diện tích theo RULE-BASED RENT BANDS (ngưỡng thủ công, không phải K-means)."""
    d = df[df["area_observed"]].copy()
    d["area_sqm"] = pd.to_numeric(d["floorArea"], errors="coerce") * SQFT_TO_SQM
    rb = M["tab_rule_based_bands"]
    edges = [(0, 3000), (3000, 6000), (6000, np.inf)]
    colors = ["#2E86C1", "#28B463", "#E67E22"]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for (lo, hi), row, c in zip(edges, rb["rows"], colors):
        g = d[(d["price"] >= lo) & (d["price"] < hi)] if np.isfinite(hi) else d[d["price"] >= lo]
        if lo == 3000:
            g = d[(d["price"] >= 3000) & (d["price"] <= 6000)]
        ax.scatter(g["area_sqm"], g["price"], s=5, alpha=0.22, c=c,
                   edgecolors="none", label=f"{row['band']} ({row['pct']}%)")
    for thr in (3000, 6000):
        ax.axhline(thr, color="grey", ls="--", lw=0.8, alpha=0.6)
    ax.set_xlim(0, np.nanpercentile(d["area_sqm"], 99))
    ax.set_ylim(0, np.nanpercentile(d["price"], 99.5))
    ax.set_xlabel("Floor area (sqm, observed only)")
    ax.set_ylabel("Monthly rent (SGD)")
    ax.set_title("Rent vs floor area by rule-based rent band\n"
                 "(fixed \\$3,000/\\$6,000 thresholds — a descriptive rule, not a clustering result)",
                 fontsize=10)
    ax.legend(title="Rule-based rent band", fontsize=9, markerscale=3, framealpha=0.9)
    fig.savefig(os.path.join(out, "fig_rent_bands_scatter.png"), dpi=DPI)
    plt.close(fig)
    P.log(f"  wrote fig_rent_bands_scatter.png  (n plotted = {len(d):,})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rent_transactions_enriched.csv")
    ap.add_argument("--manifest", default="results/manifest.json")
    ap.add_argument("--out", default="../SN_Computer_Science_2026/Figure")
    ap.add_argument("--price-filter", default="global", choices=["global", "train"])
    ap.add_argument("--infold", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    M = json.load(open(args.manifest))

    P.log("=== make_figures.py ===")
    P.log(f"  primary model: {M.get('primary_model', P.PRIMARY)}")
    P.log(f"  S1.1 config: price_filter={args.price_filter}  infold={args.infold}")
    df = P.load_and_flow(args.data, price_filter=args.price_filter)
    df, _ = P.leakage_audit(df)
    raw = df.copy()
    df = P.build_features(df)
    df["_ridx"] = df.index
    if args.infold:
        P.INFOLD_RAW = raw        # hinh se dung dung cau hinh cua pipeline

    sk_raw, sk_log = fig_distributions(df, args.out)
    fig_cluster_validation(M, args.out)
    fig_importance(M, args.out)
    pred_stats = fig_predictions(df, M, args.out)
    fig_rent_bands(df, M, args.out)

    side = dict(skew_raw=round(sk_raw, 3), skew_log=round(sk_log, 3),
                prediction_figure=pred_stats)
    with open(os.path.join(os.path.dirname(args.manifest), "figure_stats.json"), "w") as f:
        json.dump(side, f, indent=2)
    P.log("\nWROTE figure_stats.json")


if __name__ == "__main__":
    main()
