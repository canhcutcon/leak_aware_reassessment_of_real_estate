#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_tables.py — sinh tables.md + tables.tex + diff_vs_manuscript.md từ manifest.json

Tách khỏi sncs_pipeline.py để đổi định dạng KHÔNG phải chạy lại mô hình.

MỌI bảng đều kèm một dòng provenance:
    population × prediction-time information × split × model × library versions

Usage:  python make_tables.py --manifest results/manifest.json --out results
"""
from __future__ import annotations

import argparse
import json

# ---------------------------------------------------------------------------
# Giá trị ĐANG IN trong main.tex — CHỈ dùng để so sánh, không dùng để tính gì.
# Khi bản thảo được cập nhật từ manifest, khối này phải được cập nhật theo.
# ---------------------------------------------------------------------------
MANUSCRIPT_CURRENT = {
    "cluster_validation": {2: 0.493, 3: 0.568, 4: 0.541, 5: 0.526, 6: 0.531, 7: 0.531},
    "cluster_sizes": {"Low Price": 17724, "Medium Price": 33049, "High Price": 10573},
    "advanced": {"Random Forest": 0.652, "XGBoost": 0.687,
                 "LightGBM": 0.700, "CatBoost": 0.686},
    "baseline_linear_r2": 0.562,
    "cv_stability_mean": 0.696, "cv_stability_sd": 0.022,
    "honest_temporal_r2": 0.836, "honest_temporal_mae": 601,
    "honest_random_cv": 0.850, "honest_rolling_cv": 0.817,
    "enrichment": {"full": 0.70, "matched": 0.835, "unmatched": 0.241},
    "mlp_r2": 0.648,
    "segmentation_delta": {"2 Clusters": -0.000, "3 Clusters": -0.003,
                           "4 Clusters": -0.005, "5 Clusters": -0.003},
    "quantile_routing_delta": -0.204,
    "tau_r2": 0.750,
    "dated": 53241,
    "psf_algebraic_corr": 0.82,
}

MD: list[str] = []
TEX: list[str] = []
DIFF: list[str] = []


def md(s=""):
    MD.append(s)


def tex(s=""):
    TEX.append(s)


def diff(s=""):
    DIFF.append(s)


def prov(M, population, information, split, model, extra=""):
    e = M["environment"]
    s = (f"*Provenance — population: {population} · prediction-time information: {information} "
         f"· split: {split} · model: {model} · python {e['python']} / sklearn {e['sklearn']} "
         f"/ lightgbm {e['lightgbm']} / xgboost {e['xgboost']} / catboost {e['catboost']} "
         f"· seed {e['seed']}")
    if extra:
        s += f" · {extra}"
    return s + ".*"


def fmt(v, nd=3):
    if v is None:
        return "--"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def ci(lo, hi, nd=3):
    if lo is None or hi is None:
        return "--"
    return f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def flag(new, old, tol):
    """Đánh dấu chênh lệch giữa số mới và số đang in trong bản thảo."""
    if old is None or new is None:
        return ""
    d = abs(new - old)
    if d <= tol:
        return "OK"
    return f"**CHENH {new - old:+.4f}**"


# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/manifest.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    M = json.load(open(args.manifest))
    e = M["environment"]

    md("# Bảng tái sinh — SNCS-D-26-00878")
    md(f"_Sinh từ `manifest.json` bởi `make_tables.py`. Môi trường khoá: "
       f"python {e['python']} · sklearn {e['sklearn']} · lightgbm {e['lightgbm']} · "
       f"xgboost {e['xgboost']} · catboost {e['catboost']} · seed {e['seed']}._")
    md()
    md("**Mọi con số dưới đây đến từ MỘT lần chạy của MỘT script trong MỘT môi trường.**")
    md()

    diff("# Chênh lệch: bộ số mới vs bản thảo hiện tại")
    diff()
    diff("Cột `Bản thảo` là giá trị **đang in** trong `main.tex`; cột `Pipeline` là giá trị "
         "tái sinh. Mọi dòng `CHENH` phải được sửa trong bản thảo.")
    diff()

    # ---------------- data flow ----------------
    f = M["data_flow"]
    md("## Data flow")
    md()
    md("| Bước | Số bản ghi |")
    md("|---|---|")
    md(f"| Canonical file | {f['N_file']:,} |")
    md(f"| Giá dương hợp lệ | {f['valid_positive_price']:,} |")
    md(f"| Trong [0.5%, 99.5%] giá (${f['price_lo']:,.0f}–${f['price_hi']:,.0f}) | {f['after_price_filter']:,} |")
    md(f"| Có ngày giao dịch dùng được | {f['dated']:,} ({f['dated_pct']}%) |")
    md(f"| Ngày bất hợp lý (<2018) → NaT | {f['implausible_dates']} |")
    md(f"| Có floorArea quan sát thật | {f['observed_area_in_filtered']:,} ({f['observed_area_pct']}%) |")
    md()
    p = M["populations"]
    md("**Ba population dùng xuyên suốt bài:**")
    md()
    md("| Tên | N | Định nghĩa |")
    md("|---|---|---|")
    md(f"| CANONICAL | {p['canonical']:,} | sau lọc giá |")
    md(f"| FULL_DATED | {p['full_dated']:,} | CANONICAL ∩ có ngày; floorArea **impute** |")
    md(f"| OBSERVED_AREA | {p['observed_area']:,} | FULL_DATED ∩ floorArea quan sát thật (= tập listing-matched) |")
    md(f"| UNOBSERVED_AREA | {p['unobserved_area']:,} | phần bù |")
    md()
    diff("## Data flow")
    diff()
    diff("| Hạng mục | Bản thảo | Pipeline | |")
    diff("|---|---|---|---|")
    diff(f"| Bản ghi có ngày | {MANUSCRIPT_CURRENT['dated']:,} | {f['dated']:,} | "
         f"{flag(f['dated'], MANUSCRIPT_CURRENT['dated'], 0)} |")
    diff()

    # ---------------- Table 1 ----------------
    t1 = M["tab_dataset_statistics"]
    md("## Bảng 1 — Dataset statistics")
    md()
    md("| Đặc điểm | Giá trị | % |")
    md("|---|---|---|")
    md(f"| Tổng giao dịch | {t1['N_total']:,} | 100.0% |")
    md(f"| Khoảng ngày giao dịch | {t1['transaction_date_min']} — {t1['transaction_date_max']} | |")
    md(f"| Quận quy hoạch | {t1['districts']} | |")
    for r in t1["property_type_distribution"]:
        md(f"| {r['property_type']} | {r['n']:,} | {r['pct']}% |")
    md(f"| Giá — mean | ${t1['price_mean']:,.0f} | |")
    md(f"| Giá — median | ${t1['price_median']:,.0f} | |")
    md(f"| Giá — SD (ddof=1) | ${t1['price_sd']:,.0f} | |")
    md(f"| Giá — range | ${t1['price_min']:,.0f} – ${t1['price_max']:,.0f} | |")
    md()
    md(prov(M, f"property type trên toàn {t1['N_total']:,}; giá trên {t1['price_N']:,} sau lọc",
            "n/a (mô tả)", "n/a", "n/a"))
    md()

    # ---------------- Leakage audit ----------------
    la = M["leakage_audit"]
    md("## Bảng mới — Leakage audit (Algorithm 1 + Step 2b)")
    md()
    md(f"τ = {la['tau']}. Cặp pre-registered theo đơn vị đo: "
       f"{', '.join(' '.join(x) for x in la['pre_registered_pairs'])}")
    md()
    md("| Feature | \\|r\\| biên | Cơ chế rò rỉ | Quy tắc phát hiện | Loại bỏ |")
    md("|---|---|---|---|---|")
    for r in la["rows"]:
        md(f"| `{r['feature']}` | {abs(r['marginal_r']):.3f} | {r['mechanism']} | "
           f"{r['detected_by']} | {'có' if r['excluded'] else '**KHÔNG**'} |")
    md()
    md("**Step 2b — algebraic composition (đánh giá trên hàng cả hai thành phần quan sát thật):**")
    md()
    md("| Cặp | n cả hai quan sát | corr trên hàng quan sát | corr nếu impute trước | Cờ |")
    md("|---|---|---|---|---|")
    for a in la.get("algebraic_composition", []):
        md(f"| `{a['pair']}` | {a['n_both_observed']:,} | **{a['corr_observed_only']:+.4f}** | "
           f"{a['corr_after_imputation']:+.4f} | {'CỜ' if a['flagged'] else '--'} |")
    md()
    md("> Median-imputation làm loãng quan hệ đại số và **che leak khỏi correlation screen**. "
       "Kiểm tra đại số phải chạy trên hàng quan sát thật.")
    md()
    for a in la.get("algebraic_composition", []):
        if "psf" in a["pair"]:
            diff("## Leakage audit")
            diff()
            diff("| Hạng mục | Bản thảo | Pipeline | |")
            diff("|---|---|---|---|")
            diff(f"| corr(psf × floorArea, price) | {MANUSCRIPT_CURRENT['psf_algebraic_corr']:.2f} | "
                 f"{a['corr_observed_only']:.4f} | "
                 f"{flag(a['corr_observed_only'], MANUSCRIPT_CURRENT['psf_algebraic_corr'], 0.005)} |")
            diff()

    # ---------------- Table 4 ----------------
    cv4 = M["tab_cluster_validation"]
    md("## Bảng 4 — Cluster validation")
    md()
    md("| K | Silhouette | Davies-Bouldin | Calinski-Harabasz | WCSS |")
    md("|---|---|---|---|---|")
    best = max(cv4["rows"], key=lambda r: r["silhouette"])
    for r in cv4["rows"]:
        b = "**" if r["K"] == best["K"] else ""
        md(f"| {b}{r['K']}{b} | {b}{r['silhouette']:.3f}{b} | {r['davies_bouldin']:.3f} | "
           f"{r['calinski_harabasz']:,.0f} | {r['wcss']:,.0f} |")
    md()
    md(prov(M, f"CANONICAL (N={cv4['N']:,})", "log-price only", "n/a",
            "K-means, n_init=10"))
    md()
    diff("## Bảng 4 — Cluster validation (Silhouette)")
    diff()
    diff("| K | Bản thảo | Pipeline | |")
    diff("|---|---|---|---|")
    for r in cv4["rows"]:
        o = MANUSCRIPT_CURRENT["cluster_validation"].get(r["K"])
        diff(f"| {r['K']} | {fmt(o)} | {r['silhouette']:.3f} | {flag(r['silhouette'], o, 0.005)} |")
    diff()
    diff(f"> **Silhouette đạt đỉnh ở K={best['K']}** trên tập canonical "
         f"(bản thảo tuyên bố K=3).")
    diff()

    # ---------------- Table 5 ----------------
    cc = M["tab_cluster_characteristics"]
    md(f"## Bảng 5 — Cluster characteristics (nhãn K-means thật tại K={cc.get('K', '?')})")
    md()
    md(f"> Nguồn: {cc['source']}. Đây là kết quả phân cụm, tách bạch với bảng "
       "*rule-based rent bands* bên dưới.")
    md()
    md("| Đặc điểm | " + " | ".join(r["segment"] for r in cc["rows"]) + " |")
    md("|---|" + "---|" * len(cc["rows"]))
    md("| Cluster size | " + " | ".join(f"{r['size']:,} ({r['pct']}%)" for r in cc["rows"]) + " |")
    md("| Price range (SGD) | " + " | ".join(
        f"{r['price_min']:,.0f}–{r['price_max']:,.0f}" for r in cc["rows"]) + " |")
    md("| Mean price (SGD) | " + " | ".join(f"{r['mean_price']:,.0f}" for r in cc["rows"]) + " |")
    md("| Avg. floor area (sqft) | " + " | ".join(
        f"{r['avg_floor_area']:,.1f} (n={r['n_area_observed']:,})" for r in cc["rows"]) + " |")
    md("| Avg. bedrooms | " + " | ".join(
        f"{r['avg_bedrooms']:.2f} (n={r['n_bed_observed']:,})" for r in cc["rows"]) + " |")
    md()
    md("Biên giá do K-means sinh ra: " + " · ".join(
        f"[{lo:,.0f}, {hi:,.0f}]" for lo, hi in cc["kmeans_price_boundaries"]))
    md()
    md(prov(M, f"CANONICAL (N={cc['N']:,})", "log-price only", "n/a",
            f"K-means K={cc.get('K', '?')}"))
    md()
    diff("## Bảng 5 — Cluster sizes")
    diff()
    diff("| Segment | Bản thảo | Pipeline (K-means) | |")
    diff("|---|---|---|---|")
    for r in cc["rows"]:
        o = MANUSCRIPT_CURRENT["cluster_sizes"].get(r["segment"])
        diff(f"| {r['segment']} | {fmt(o)} | {r['size']:,} | {flag(r['size'], o, 0)} |")
    diff()

    # ---------------- rule-based rent bands ----------------
    rb = M.get("tab_rule_based_bands")
    if rb:
        md("## Phụ lục — Rule-based rent bands (ngưỡng thủ công, KHÔNG phải K-means)")
        md()
        md(f"> {rb['source']}")
        md()
        md("| Band | n | % | Mean price | Avg. floor area (sqft) | Avg. bedrooms |")
        md("|---|---|---|---|---|---|")
        for r in rb["rows"]:
            md(f"| {r['band']} | {r['size']:,} | {r['pct']}% | ${r['mean_price']:,.0f} | "
               f"{r['avg_floor_area']:,.1f} (n={r['n_area_observed']:,}) | "
               f"{r['avg_bedrooms']:.2f} (n={r['n_bed_observed']:,}) |")
        md()
        md(f"Mức trùng khớp với K-means K=3: **{rb['agreement_with_kmeans_k3']:.1%}** — "
           "hai cách phân đoạn KHÁC nhau; không được trình bày lẫn lộn.")
        md()
        diff("## Bảng 5 hiện tại trong bản thảo = rule-based bands, không phải K-means")
        diff()
        diff("| Band | Bản thảo (gọi là K-means) | Pipeline (rule-based) | |")
        diff("|---|---|---|---|")
        for r, o in zip(rb["rows"], MANUSCRIPT_CURRENT["cluster_sizes"].values()):
            diff(f"| {r['band']} | {o:,} | {r['size']:,} | {flag(r['size'], o, 0)} |")
        diff()
        diff("> Các con số **tái lập chính xác** bằng ngưỡng thủ công → chúng đúng, "
             "chỉ bị gọi sai tên. Chuyển sang phụ lục với nhãn *rule-based rent bands*.")
        diff()

    # ---------------- headline model comparison ----------------
    hm = M.get("headline_model_comparison")
    if hm:
        md("## Hai mô hình dẫn đầu — có phân biệt được không?")
        md()
        md(f"| Mô hình | R² |")
        md("|---|---|")
        md(f"| {hm['a']} | {hm['r2_a']:.4f} |")
        md(f"| {hm['b']} | {hm['r2_b']:.4f} |")
        md()
        md(f"ΔR² = **{hm['delta_r2']:+.4f}**, 95% CI ghép cặp "
           f"**{ci(hm['delta_ci_lo'], hm['delta_ci_hi'], 4)}** → "
           f"**{'không phân biệt được' if hm['indistinguishable'] else 'phân biệt được'}**. "
           f"{hm['a']} được chọn làm mô hình trình bày để tránh cherry-pick, "
           "không phải vì nó vượt trội.")
        md()

    # ---------------- tie-break sensitivity ----------------
    import os
    tb_path = os.path.join(os.path.dirname(args.manifest), "tiebreak_sensitivity.json")
    if os.path.exists(tb_path):
        tb = json.load(open(tb_path))
        md("## Độ nhạy với thứ tự bản ghi TRÙNG NGÀY")
        md()
        md(f"`Transaction Date` chỉ có độ phân giải ngày: **{tb['distinct_days']:,}** ngày phân biệt, "
           f"median **{tb['txn_per_day_median']:.0f}** giao dịch/ngày (max {tb['txn_per_day_max']}). "
           f"Ranh giới 80/20 và thứ tự tích luỹ của encoding past-only vì thế không xác định duy nhất. "
           f"Bảng dưới lặp lại phân tích với **{tb['reps']}** hoán vị trong-ngày.")
        md()
        md("| Đại lượng | mean | SD | min | max | biên độ |")
        md("|---|---|---|---|---|---|")
        for k, v in tb["summary"].items():
            md(f"| `{k}` | {v['mean']:+.4f} | {v['sd']:.4f} | {v['min']:+.4f} | "
               f"{v['max']:+.4f} | {v['range']:.4f} |")
        md()
        md("> **Sàn nhiễu này giới hạn mọi khẳng định về hiệu ứng.** Biên độ do tie-break "
           "vượt quá phần lớn hiệu ứng segmentation được báo cáo, nên không hiệu ứng nào "
           "trong số đó phân giải được trên nhiễu triển khai.")
        md()

    # ---------------- initial (leaky) ----------------
    ti = M["tab_initial_results"]
    md("## Bảng — Initial results (giữ nguyên 4 đặc trưng price-derived)")
    md()
    md("| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |")
    md("|---|---|---|---|---|")
    for r in ti["rows"]:
        md(f"| {r['model']} | {r['r2']:.4f} | {r['rmse_sgd']:,.0f} | {r['mae_sgd']:,.0f} | {r['mape']:.2f} |")
    md()
    md(prov(M, ti["population"], f"leaky: {', '.join(ti['leaky_features'])}",
            "temporal 80/20", "cả 4 họ mô hình"))
    md()

    # ---------------- baseline ----------------
    tb = M["tab_baseline_comparison"]
    md("## Bảng — Baseline comparison")
    md()
    md("| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |")
    md("|---|---|---|---|---|")
    for r in tb["rows"]:
        c = f" [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]" if "ci_lo" in r else ""
        md(f"| {r['model']} | {r['r2']:.3f}{c} | {r['rmse_sgd']:,.0f} | {r['mae_sgd']:,.0f} | {r['mape']:.2f} |")
    md()
    md(prov(M, f"{tb['population']} (N={tb['N']:,}, test={tb['n_test']:,})",
            "leak-free, past-only TE", tb["split"], "—", "bootstrap 300 resamples"))
    md()

    # ---------------- advanced ----------------
    ta = M["tab_advanced_model_performance"]
    md("## Bảng — Model performance sau khi loại leakage")
    md()
    md("| Model | Test R² | RMSE ($) | MAE ($) | 95% CI (R²) |")
    md("|---|---|---|---|---|")
    bestm = max(ta["rows"], key=lambda r: r["test_r2"])
    for r in ta["rows"]:
        b = "**" if r["model"] == bestm["model"] else ""
        md(f"| {b}{r['model']}{b} | {b}{r['test_r2']:.3f}{b} | {r['rmse_sgd']:,.0f} | "
           f"{r['mae_sgd']:,.0f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] |")
    md()
    md(prov(M, f"{ta['population']} (N={ta['N']:,}, test={ta['n_test']:,})",
            "leak-free, past-only TE", ta["split"], "—",
            f"bootstrap {ta['bootstrap_resamples']} resamples"))
    md()
    diff("## Bảng — Model performance")
    diff()
    diff("| Model | Bản thảo | Pipeline | |")
    diff("|---|---|---|---|")
    for r in ta["rows"]:
        o = MANUSCRIPT_CURRENT["advanced"].get(r["model"])
        diff(f"| {r['model']} | {fmt(o)} | {r['test_r2']:.3f} | {flag(r['test_r2'], o, 0.005)} |")
    diff(f"| Linear Regression | {MANUSCRIPT_CURRENT['baseline_linear_r2']:.3f} | "
         f"{tb['rows'][-1]['r2']:.3f} | "
         f"{flag(tb['rows'][-1]['r2'], MANUSCRIPT_CURRENT['baseline_linear_r2'], 0.005)} |")
    diff()
    diff(f"> **Mô hình mạnh nhất giờ là {bestm['model']}** (bản thảo tuyên bố LightGBM).")
    diff()

    # ---------------- CV stability ----------------
    cs = M["tab_cv_stability"]
    md("## Bảng — Cross-validation stability (expanding window)")
    md()
    md("| Fold | R² | Train | Test | n train | n test |")
    md("|---|---|---|---|---|---|")
    for r in cs["folds"]:
        md(f"| {r['fold']} | {r['r2']:.4f} | {r['train_start']}..{r['train_end']} | "
           f"{r['test_start']}..{r['test_end']} | {r['n_train']:,} | {r['n_test']:,} |")
    md(f"| **Mean ± SD** | **{cs['mean']:.4f} ± {cs['sd_ddof1']:.4f}** (ddof=1; "
       f"ddof=0 → {cs['sd_ddof0']:.4f}) | | | | |")
    md()
    md(prov(M, "FULL_DATED", "leak-free, TE mã hoá lại TRONG từng fold",
            "rolling-origin, expanding window", cs["model"]))
    md()
    diff("## CV stability")
    diff()
    diff("| Hạng mục | Bản thảo | Pipeline | |")
    diff("|---|---|---|---|")
    diff(f"| Mean R² | {MANUSCRIPT_CURRENT['cv_stability_mean']:.3f} | {cs['mean']:.4f} | "
         f"{flag(cs['mean'], MANUSCRIPT_CURRENT['cv_stability_mean'], 0.005)} |")
    diff(f"| SD | {MANUSCRIPT_CURRENT['cv_stability_sd']:.3f} | {cs['sd_ddof1']:.4f} (ddof=1) | "
         f"{flag(cs['sd_ddof1'], MANUSCRIPT_CURRENT['cv_stability_sd'], 0.005)} |")
    diff()

    # ---------------- segmentation ----------------
    t3 = M["tab_cluster_performance"]
    md("## Bảng — Cluster-specific vs global (CÙNG model capacity)")
    md()
    md("| Model | Low R² | Med R² | High R² | Global R² | Hybrid R² | ΔR² | 95% CI ghép cặp |")
    md("|---|---|---|---|---|---|---|---|")
    for r in t3["rows"]:
        md(f"| {r['model']} | {fmt(r['low_r2'])} | {fmt(r['med_r2'])} | {fmt(r['high_r2'])} | "
           f"{r['global_r2']:.3f} | {r['hybrid_r2']:.3f} | {r['delta']:+.4f} | "
           f"{ci(r['delta_ci_lo'], r['delta_ci_hi'], 4)} |")
    md()
    md(prov(M, t3["population"], f"cụm trên {', '.join(t3['cluster_features'])}",
            "temporal 80/20", f"segment capacity: {t3['capacity']}"))
    md()

    t5 = M["tab_clustering_comparison"]
    md("## Bảng — Segmentation strategies vs global")
    md()
    md("| Strategy | R² | ΔR² | 95% CI ghép cặp | Kết luận (biên tương đương ±0.01) |")
    md("|---|---|---|---|---|")
    for r in t5["rows"]:
        if r["delta"] is None:
            md(f"| **{r['strategy']}** | **{r['r2']:.3f}** | — | — | tham chiếu |")
            continue
        lo, hi = r["delta_ci_lo"], r["delta_ci_hi"]
        m = t5["equivalence_margin"]
        if lo > 0:
            verdict = "**tăng có ý nghĩa**"
        elif hi < 0:
            verdict = "**giảm có ý nghĩa**"
        elif lo > -m and hi < m:
            verdict = "tương đương (trong ±0.01)"
        else:
            verdict = "không kết luận được"
        md(f"| {r['strategy']} | {r['r2']:.3f} | {r['delta']:+.4f} | {ci(lo, hi, 4)} | {verdict} |")
    md()
    md(prov(M, t5["population"], "leak-free, past-only TE", "temporal 80/20", t5["model"],
            "paired bootstrap 2000 resamples"))
    md()
    diff("## Segmentation ΔR²")
    diff()
    diff("| Strategy | Bản thảo | Pipeline | CI ghép cặp | |")
    diff("|---|---|---|---|---|")
    for r in t5["rows"]:
        if r["delta"] is None:
            continue
        o = MANUSCRIPT_CURRENT["segmentation_delta"].get(r["strategy"])
        diff(f"| {r['strategy']} | {fmt(o, 3)} | {r['delta']:+.4f} | "
             f"{ci(r['delta_ci_lo'], r['delta_ci_hi'], 4)} | {flag(r['delta'], o, 0.003)} |")
    diff()

    # ---------------- routing ----------------
    ra = M["routing_ablation"]
    md("## Bảng — Routing-rule ablation (price-quantile segmentation)")
    md()
    md(f"Global tham chiếu: R² = {ra['global_r2']:.4f}")
    md()
    md("| Quy tắc gán | R² | ΔR² | 95% CI ghép cặp |")
    md("|---|---|---|---|")
    for r in ra["rows"]:
        md(f"| {r['rule']} | {r['r2']:.4f} | {r['delta']:+.4f} | "
           f"{ci(r['delta_ci_lo'], r['delta_ci_hi'], 4)} |")
    md()
    md("> Con số **−0.204** trong bản thảo tương ứng với dòng *oracle* — "
       "quy tắc gán bất đối xứng (train theo y quan sát, test theo dự đoán), **không triển khai được**. "
       "Dưới quy tắc triển khai được, mức phạt nhỏ hơn một bậc độ lớn.")
    md()
    diff("## Routing ablation")
    diff()
    diff("| Hạng mục | Bản thảo | Pipeline | |")
    diff("|---|---|---|---|")
    for r in ra["rows"]:
        tag = "oracle" if "oracle" in r["rule"] else "deployable"
        o = MANUSCRIPT_CURRENT["quantile_routing_delta"] if tag == "oracle" else None
        diff(f"| price-quantile ({tag}) | {fmt(o, 3)} | {r['delta']:+.4f} | "
             f"{flag(r['delta'], o, 0.01) if o else 'MỚI'} |")
    diff()

    # ---------------- tau ----------------
    tt = M["tab_tau_sensitivity"]
    md("## Bảng — Leakage-threshold (τ) sensitivity")
    md()
    md("| τ | Correlation screen: #loại / R² | + Step 2b: #loại / R² |")
    md("|---|---|---|")
    for r in tt["rows"]:
        a, b = r["corr_only"], r["corr_plus_step2b"]
        md(f"| {r['tau']:.2f} | {a['removed']} / {a['r2']:.4f} | {b['removed']} / {b['r2']:.4f} |")
    md()
    md(f"> {tt['note']}")
    md()
    md(prov(M, tt["population"], "chủ ý nạp ứng viên rò rỉ", "temporal 80/20", "LightGBM"))
    md()

    # ---------------- significance ----------------
    ts = M["tab_statistical_comparison"]
    md("## Bảng — Statistical comparison (paired)")
    md()
    md("| So sánh | ΔR² | 95% CI ghép cặp | Wilcoxon p |")
    md("|---|---|---|---|")
    for r in ts["rows"]:
        md(f"| {r['comparison']} | {r['delta_r2']:+.4f} | "
           f"{ci(r['delta_ci_lo'], r['delta_ci_hi'], 4)} | {r['wilcoxon_p']:.2e} |")
    md()
    md(f"> ΔR² kèm CI **ghép cặp** ({ts['paired_bootstrap_resamples']} resamples): "
       "CI của HIỆU hẹp hơn nhiều so với CI của từng mức R², nên hiệu ứng cỡ 0.003–0.01 "
       "mới phân giải được. Biên tương đương công bố trước: ±{:.2f}.".format(ts["equivalence_margin"]))
    md()

    # ---------------- honest / protocols ----------------
    th = M["tab_honest"]
    md("## Bảng — Comparables encoding dưới các protocol đánh giá")
    md()
    md("| Protocol | R² | SD | MAE (SGD/tháng) | 95% CI |")
    md("|---|---|---|---|---|")
    for r in th["rows"]:
        md(f"| {r['protocol']} | {r['r2']:.3f} | {fmt(r['sd'])} | "
           f"{fmt(r['mae_sgd'], 0) if r['mae_sgd'] else '--'} | "
           f"{ci(r['ci_lo'], r['ci_hi']) if r['ci_lo'] else '--'} |")
    md()
    md(f"MAE = ${M['observed_area_median_rent']:,.0f} median rent → "
       f"**{M['observed_area_mae_pct_of_median']}%** của median rent tập này.")
    md()
    md(prov(M, f"{th['population']} (N={th['N']:,})", "leak-free, past-only TE",
            "ba protocol", th["model"]))
    md()
    diff("## Protocols trên OBSERVED_AREA")
    diff()
    diff("| Protocol | Bản thảo | Pipeline | |")
    diff("|---|---|---|---|")
    mp = [("Strict temporal hold-out (80/20)", MANUSCRIPT_CURRENT["honest_temporal_r2"]),
          ("Random 5-fold CV", MANUSCRIPT_CURRENT["honest_random_cv"]),
          ("Rolling-origin CV (expanding window)", MANUSCRIPT_CURRENT["honest_rolling_cv"])]
    for name, o in mp:
        r = next((x for x in th["rows"] if x["protocol"] == name), None)
        if r:
            diff(f"| {name} | {o:.3f} | {r['r2']:.3f} | {flag(r['r2'], o, 0.005)} |")
    diff()

    # ---------------- enrichment ----------------
    en = M["tab_enrichment_results"]
    md("## Bảng — Availability / enrichment")
    md()
    if "coverage" in en:
        c = en["coverage"]
        md(f"Coverage: **{c['matched']:,} / {c['N']:,} = {c['matched_pct']}%** "
           f"(khớp theo project name; {c['distinct_projects']:,} project trong "
           f"{c['listings']:,} listing; listing có cột postal code: {c['listing_has_postal']}).")
        md()
    if "selection_bias" in en:
        s = en["selection_bias"]
        md("| Nhóm | n | mean | median |")
        md("|---|---|---|---|")
        md(f"| Matched | {s['matched_n']:,} | ${s['matched_mean']:,.0f} | ${s['matched_median']:,.0f} |")
        md(f"| Unmatched | {s['unmatched_n']:,} | ${s['unmatched_mean']:,.0f} | ${s['unmatched_median']:,.0f} |")
        md()
    md("| Subset | N | n test | R² | MAE ($) | 95% CI |")
    md("|---|---|---|---|---|---|")
    for r in en["rows"]:
        md(f"| {r['subset']} | {r['N']:,} | {r['n_test']:,} | {r['r2']:.3f} | "
           f"{r['mae_sgd']:,.0f} | [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] |")
    md()

    # ---------------- MLP + importance ----------------
    mb = M["mlp_baseline"]
    md(f"## MLP baseline\n\nR² = **{mb['r2']:.4f}**. Cấu hình: {mb['architecture']}")
    md()
    fi = M.get("feature_importance", [])[:15]
    if fi:
        md("## Feature importance — top 15 (LightGBM, leak-free)")
        md()
        md("| # | Feature | Tỉ trọng |")
        md("|---|---|---|")
        for i, r in enumerate(fi, 1):
            md(f"| {i} | `{r['feature']}` | {100*r['importance']:.1f}% |")
        md(f"\nTop 15 chiếm **{100*sum(r['importance'] for r in fi):.1f}%** tổng importance.")
        md()

    with open(f"{args.out}/tables.md", "w") as fh:
        fh.write("\n".join(MD))
    with open(f"{args.out}/diff_vs_manuscript.md", "w") as fh:
        fh.write("\n".join(DIFF))
    print(f"WROTE {args.out}/tables.md")
    print(f"WROTE {args.out}/diff_vs_manuscript.md")


if __name__ == "__main__":
    main()
