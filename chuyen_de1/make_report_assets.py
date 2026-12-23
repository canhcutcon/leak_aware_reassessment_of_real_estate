"""Chuyên đề 1 — Việc 6: sinh toàn bộ bảng và hình cho Chương 3 / slide từ MỘT bộ artifact.

Chỉ đọc kết quả của các bước 01–06 trong results_chuyen_de1/; huấn luyện lại đúng
một mô hình (RF, cea_only, split hold-out) để tính permutation importance.

Cấu hình được trình bày: Random Forest + cea_only. RF là mô hình chính đã định
trước trong sncs_pipeline (PRIMARY), không chọn theo điểm hold-out; cea_only là
tập đặc trưng triển khai được, không phụ thuộc tin đăng không có ngày.

Đầu ra (--out): figures/*.png (200 dpi, nền sáng), tables/*.csv (số thô),
tables.md (bảng định dạng kiểu Việt Nam để dán vào Word), CHANGES.md, manifest.json.

Chạy (.venv_cd1):
  python chuyen_de1/make_report_assets.py --transactions ... --enriched ... \
      --results results_chuyen_de1 --out results_chuyen_de1/07_report_assets
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sstats  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sncs_pipeline as P  # noqa: E402
from data_audit import git_commit, sha256  # noqa: E402
from protocol import FEATURE_SETS, SEED, ProtocolConfig, design, load_frame, make_splits  # noqa: E402

# ---- bảng màu (dataviz reference palette, nền sáng; đã chạy validate_palette.js) ----
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#eda100"]   # validate_palette.js: PASS (5 slot)
FS_LABEL = {"cea_only": "CEA-only",
            "cea_struct": "CEA + cấu trúc tòa",
            "cea_struct_price": "CEA + cấu trúc + mức giá chào",
            "control_random_pick": "Ghép cũ, chọn tin ngẫu nhiên",
            "leak_control_old_match": "Ghép cũ, chọn tin theo giá thật"}
FS_ORDER = list(FS_LABEL)
FS_COLOR = dict(zip(FS_ORDER, SERIES))
METHOD_LABEL = {"kmeans_covariates": "K-Means trên đặc trưng đầu vào",
                "kmeans_predicted": "K-Means trên giá dự đoán",
                "bands_predicted": "Dải giá dự đoán (ngưỡng phân vị)",
                "oracle_true_price": "Oracle: K-Means trên giá thật"}
PRESENTED = ("cea_only", "Random Forest")

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titlesize": 10, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})


DECIMAL = "vn"   # "vn": 1.234,5 | "en": 1,234.5 (theo quy ước của báo cáo Word hiện có)


def vn(x, d=3):
    """Định dạng số theo DECIMAL (mặc định kiểu Việt Nam: phẩy thập phân, chấm nghìn)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    s = f"{x:,.{d}f}"
    if DECIMAL == "en":
        return s
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def ci(lo, hi, d=3):
    return f"[{vn(lo, d)}; {vn(hi, d)}]"


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


FEAT_LABEL = {"te_project": "TE dự án (giá lịch sử)", "te_postal": "TE mã bưu chính",
              "te_sector": "TE khu bưu chính (2 số đầu)", "cnt_project": "Số giao dịch trước, cùng dự án",
              "cnt_postal": "Số giao dịch trước, cùng mã bưu chính", "ptype_e": "Loại hình",
              "floor_num": "Tầng", "pdistrict": "Quận bưu chính D01–D28",
              "project_missing": "Thiếu tên dự án (NIL)", "year": "Năm", "days": "Số ngày từ đầu train",
              "msin": "Mùa vụ (sin tháng)", "mcos": "Mùa vụ (cos tháng)"}


def tick_vn(v, _pos=None):
    if abs(v - round(v)) < 1e-9:
        s = vn(round(v), 0)
    else:
        s = f"{v:.3f}".rstrip("0")
        s = s if DECIMAL == "en" else s.replace(".", ",")
    return s.replace("-", "−")


def save(fig, path):
    from matplotlib.ticker import FuncFormatter
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            # Chỉ trục số mặc định; giữ nguyên nhãn chữ (tên mô hình, đặc trưng)
            if scale == "linear" and type(axis.get_major_formatter()) is matplotlib.ticker.ScalarFormatter:
                axis.set_major_formatter(FuncFormatter(tick_vn))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    for a in ("transactions", "enriched", "results", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--decimal", choices=["vn", "en"], default="vn")
    ap.add_argument("--font-size", type=float, default=9.0,
                    help="cỡ chữ gốc của hình; 11 cho bản trình chiếu")
    args = ap.parse_args()
    global DECIMAL
    DECIMAL = args.decimal
    plt.rcParams.update({"font.size": args.font_size, "axes.titlesize": args.font_size * 10 / 9})
    R = args.results
    figd, tabd = args.out / "figures", args.out / "tables"
    figd.mkdir(parents=True, exist_ok=True)
    tabd.mkdir(parents=True, exist_ok=True)
    md = ["# Bảng số liệu Chuyên đề 1",
          f"Sinh tự động bởi `chuyen_de1/make_report_assets.py` ngày {datetime.now():%d/%m/%Y}. "
          "Mọi số lấy từ `results_chuyen_de1/`; không chép tay.", ""]

    audit = json.loads((R / "01_data_audit/data_audit.json").read_text(encoding="utf-8"))
    flow = pd.read_csv(R / "01_data_audit/data_flow.csv")
    hold = pd.read_csv(R / "04_models/holdout_metrics.csv")
    cvs = pd.read_csv(R / "04_models/cv_summary.csv")
    byp = pd.read_csv(R / "04_models/holdout_by_ptype.csv")
    pair = pd.read_csv(R / "05_paired/paired_comparisons.csv")
    seg_sel = pd.read_csv(R / "06_segmentation/cv_selection.csv")
    seg_hold = pd.read_csv(R / "06_segmentation/holdout_segmented_vs_global.csv")
    preds = pd.read_csv(R / "04_models/predictions_holdout.csv")
    split = pd.read_csv(R / "03_protocol/split_manifest.csv")

    cfg = ProtocolConfig()
    f = load_frame(args.transactions, args.enriched, R / "01_data_audit", R / "02_title_enrichment")

    # ---------------- Bảng 1 + Hình 1: luồng mẫu ----------------
    main_flow = flow[flow["step"].str.match(r"^\d")].copy()
    t1 = pd.DataFrame({"Bước": main_flow["rule"], "Số dòng còn lại": main_flow["n"].map(lambda v: vn(v, 0)),
                       "Bị loại ở bước này": main_flow["dropped"].map(lambda v: vn(float(v), 0))})
    side = flow[~flow["step"].str.match(r"^\d")]
    main_flow.to_csv(tabd / "t1_data_flow.csv", index=False)
    md += ["## Bảng 1. Luồng mẫu", "", md_table(t1), "",
           "Ngoài luồng chính: " + "; ".join(f"{r.rule.replace('Phụ: ', '')}: {vn(r.n, 0)}"
                                              for r in side.itertuples()) + ".", ""]

    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    labels = ["Toàn bộ giao dịch CEA", "Giá > 0", "Có ngày giao dịch", "Ngày ≥ 01/01/2018",
              "Chỉ thuê nguyên căn (mẫu chính)"][:len(main_flow)]
    y = np.arange(len(main_flow))[::-1]
    ax.barh(y, main_flow["n"], color=SERIES[0], height=0.6)
    for yi, v in zip(y, main_flow["n"]):
        ax.text(v + 600, yi, vn(v, 0), va="center", color=INK, fontsize="small")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, main_flow["n"].max() * 1.15)
    ax.set_xlabel("Số dòng")
    ax.grid(axis="y", visible=False)
    ax.set_title("Luồng mẫu từ dữ liệu giao dịch tới mẫu chính", loc="left")
    save(fig, figd / "fig01_data_flow.png")

    # ---------------- Bảng 2 + Hình 2: mô tả mẫu và phân phối giá ----------------
    rows = []
    for pt, g in [("Toàn mẫu", f)] + list(f.groupby("ptype")):
        q = g["price"].quantile([.05, .25, .5, .75, .95])
        rows.append({"Loại hình": pt, "n": vn(len(g), 0),
                     "Trung vị (SGD/tháng)": vn(q[.5], 0),
                     "P25–P75 (SGD/tháng)": f"{vn(q[.25], 0)}–{vn(q[.75], 0)}",
                     "P5–P95 (SGD/tháng)": f"{vn(q[.05], 0)}–{vn(q[.95], 0)}"})
    t2 = pd.DataFrame(rows)
    t2.to_csv(tabd / "t2_sample_by_ptype.csv", index=False)
    ms = audit["main_sample"]
    md += ["## Bảng 2. Mô tả mẫu chính theo loại hình", "",
           f"Mẫu chính: {vn(ms['n'], 0)} giao dịch thuê nguyên căn, "
           f"{pd.Timestamp(ms['date_min']):%d/%m/%Y}–{pd.Timestamp(ms['date_max']):%d/%m/%Y}.", "",
           md_table(t2), ""]

    price, ylog = f["price"].to_numpy(), f["y"].to_numpy()
    cap = np.quantile(price, 0.995)
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.8))
    axs[0].hist(price[price <= cap], bins=60, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
    axs[0].set_title(f"Giá thuê (SGD/tháng), độ lệch = {vn(sstats.skew(price), 1)}", loc="left")
    axs[0].set_xlabel(f"Giá; trục cắt ở P99,5 = {vn(cap, 0)} ({vn((price > cap).sum(), 0)} dòng ngoài khung)")
    axs[1].hist(ylog, bins=60, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
    axs[1].set_title(f"log(1 + giá), độ lệch = {vn(sstats.skew(ylog), 2)}", loc="left")
    axs[1].set_xlabel("log(1 + giá); toàn bộ mẫu")
    for a in axs:
        a.set_ylabel("Số giao dịch")
    fig.suptitle(f"Phân phối giá thuê, mẫu chính n = {vn(len(price), 0)} (độ lệch tính trên toàn bộ mẫu)",
                 x=0.01, ha="left", fontsize="medium", color=INK2)
    fig.tight_layout()
    save(fig, figd / "fig02_price_distribution.png")

    # ---------------- Bảng 3: split ----------------
    t3 = split.rename(columns={"split": "Split", "n_train": "n train", "n_test": "n test"})
    t3["Train"] = [f"{pd.Timestamp(a):%d/%m/%Y}–{pd.Timestamp(b):%d/%m/%Y}"
                   for a, b in zip(split.train_first, split.train_last)]
    t3["Test"] = [f"{pd.Timestamp(a):%d/%m/%Y}–{pd.Timestamp(b):%d/%m/%Y}"
                  for a, b in zip(split.test_first, split.test_last)]
    t3 = t3[["Split", "Train", "n train", "Test", "n test"]]
    for c in ("n train", "n test"):
        t3[c] = t3[c].map(lambda v: vn(v, 0))
    split.to_csv(tabd / "t3_splits.csv", index=False)
    md += ["## Bảng 3. Chia dữ liệu theo thời gian (cắt theo ngày nguyên)", "", md_table(t3), "",
           "Hold-out bị khóa: chọn K, cấu hình và nhánh làm giàu chỉ dựa trên cv1–cv5.", ""]

    # ---------------- Bảng 4: mô hình hold-out (cea_only) ----------------
    h = hold[hold.feature_set == "cea_only"]
    order = ["Median baseline", "Linear regression", "Random Forest", "XGBoost", "LightGBM", "CatBoost"]
    rows = []
    for m in order:
        a = h[(h.model == m) & (h.population == "all_test")].iloc[0]
        b = h[(h.model == m) & (h.population == "in_train_price_range")].iloc[0]
        rows.append({"Mô hình": m, "R² (log)": vn(a.r2_log), "R² (giá)": vn(a.r2_price),
                     "MAE (SGD/tháng)": vn(a.mae_sgd, 0), "RMSE (SGD/tháng)": vn(a.rmse_sgd, 0),
                     "MAE sau smearing (SGD/tháng)": vn(a.mae_sgd_smeared, 0),
                     "R² (log), test trong ngưỡng": vn(b.r2_log),
                     "MAE (SGD/tháng), test trong ngưỡng": vn(b.mae_sgd, 0),
                     "Thời gian fit (s)": vn(a.fit_seconds, 1)})
    t4 = pd.DataFrame(rows)
    h.to_csv(tabd / "t4_holdout_cea_only.csv", index=False)
    n_all = int(h[h.population == "all_test"].n.iloc[0])
    n_in = int(h[h.population == "in_train_price_range"].n.iloc[0])
    md += ["## Bảng 4. Hiệu năng trên hold-out, tập đặc trưng CEA-only", "",
           f"Toàn test n = {vn(n_all, 0)}; test trong ngưỡng giá học từ train n = {vn(n_in, 0)}. "
           "Giá dự đoán = exp(ẑ) − 1 với ẑ là dự đoán trên log(1 + giá), chưa hiệu chỉnh sai lệch; cột smearing "
           "dùng exp(ẑ) × S − 1, S theo Duan (1983) [SEMINAL — định nghĩa gốc] "
           "ước lượng từ phần dư ngoài mẫu trong train. Cấu hình mô hình cố định, không tìm siêu tham số.",
           "", md_table(t4), ""]

    # ---------------- Bảng 5: CV ----------------
    rows = []
    for fs in FS_ORDER:
        for m in order:
            r = cvs[(cvs.feature_set == fs) & (cvs.model == m)].iloc[0]
            rows.append({"Tập đặc trưng": FS_LABEL[fs], "Mô hình": m, "Số fold": int(r.n_folds),
                         "R² (log), TB ± SD": f"{vn(r.r2_log_mean)} ± {vn(r.r2_log_std)}",
                         "MAE (SGD/tháng), TB ± SD": (f"{vn(r.mae_sgd_mean, 0)} ± {vn(r.mae_sgd_std, 0)}"
                                                      if m != "Linear regression" else "— (xem ghi chú)")})
    t5 = pd.DataFrame(rows)
    cvs.to_csv(tabd / "t5_cv_summary.csv", index=False)
    md += ["## Bảng 5. Rolling-origin CV 5 fold trên phần dev", "",
           "SD là độ lệch chuẩn mẫu qua các fold thực tế. Ghi chú: hồi quy tuyến tính có dự đoán ngoại suy "
           "cực lớn ở fold cv2 nên MAE thang giá không có ý nghĩa; R² (log) vẫn hợp lệ.", "",
           md_table(t5), ""]

    # ---------------- Bảng 6 + Hình 3: so sánh làm giàu ----------------
    tree = ["Random Forest", "XGBoost", "LightGBM", "CatBoost"]
    rows = []
    for pop, pl in [("all_test", "Toàn test"), ("title_matched", "Dòng ghép được theo title")]:
        for r in pair[(pair.population == pop)].itertuples():
            rows.append({"Quần thể": pl, "Mô hình": r.model, "So sánh": r.comparison,
                         "ΔR² (log)": vn(r.d_r2_log, 4), "CI 95% (cụm tòa)": ci(r.d_r2_cluster_lo, r.d_r2_cluster_hi, 4),
                         "ΔMAE (SGD/tháng)": vn(r.d_mae_sgd, 1),
                         "CI 95% ΔMAE (cụm tòa)": ci(r.d_mae_cluster_lo, r.d_mae_cluster_hi, 1)})
    t6 = pd.DataFrame(rows)
    pair.to_csv(tabd / "t6_enrichment_paired.csv", index=False)
    md += ["## Bảng 6. So sánh ghép cặp giữa các điều kiện thông tin (hold-out)", "",
           "Cùng dòng test, cùng mô hình. CI percentile, bootstrap 2.000 lần theo cụm tòa/dự án; "
           "chưa tính phụ thuộc thời gian, chưa hiệu chỉnh so sánh bội. Hàng 'leak_control_old_match' "
           "là đối chứng rò rỉ, không phải mô hình triển khai.", "", md_table(t6), ""]

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9), gridspec_kw=dict(width_ratios=[1, 1]))
    left = [("cea_struct − cea_only", "cea_struct", "o", "+ cấu trúc"),
            ("cea_struct_price − cea_only", "cea_struct_price", "o", "+ cấu trúc + giá chào")]
    right = [("control_random_pick − cea_only", "control_random_pick", "o", "ngẫu nhiên − CEA"),
             ("leak_control_old_match − cea_only", "leak_control_old_match", "D", "theo giá − CEA"),
             ("leak_control_old_match − control_random_pick", "leak_control_old_match", "s",
              "theo giá − ngẫu nhiên")]
    pa = pair[pair.population == "all_test"]
    for ax, sub, title in [(axs[0], left, "Ghép theo tên tòa − CEA-only"),
                           (axs[1], right, "Ghép cũ: chọn tin ngẫu nhiên / theo giá thật")]:
        ylab, yi = [], 0
        for mi, m in enumerate(tree):
            for cname, fs, mk, short in sub:
                r = pa[(pa.model == m) & (pa.comparison == cname)].iloc[0]
                ax.errorbar(r.d_r2_log, yi, xerr=[[r.d_r2_log - r.d_r2_cluster_lo], [r.d_r2_cluster_hi - r.d_r2_log]],
                            fmt="none", ecolor=FS_COLOR[fs], elinewidth=2, capsize=0)
                ax.scatter(r.d_r2_log, yi, s=36, color=FS_COLOR[fs], edgecolor=SURFACE, linewidth=1.5,
                           zorder=3, marker=mk)
                ylab.append(f"{m} · {short}")
                yi += 1
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_yticks(range(yi), ylab, fontsize="small")
        ax.invert_yaxis()
        ax.set_xlabel("ΔR² (log), CI 95%")
        ax.set_title(title, loc="left", fontsize="medium")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Toàn test hold-out; chấm = ΔR², thanh = CI 95% bootstrap 2.000 lần theo cụm tòa; "
                 "bên phải đường 0 là tốt hơn. Hai bảng có thang trục x riêng.",
                 x=0.01, ha="left", fontsize="small", color=INK2)
    fig.tight_layout()
    save(fig, figd / "fig03_enrichment_paired.png")

    # ---------------- Hình 4: so R² hold-out theo tập đặc trưng (cột) ----------------
    hh = hold[hold.population == "all_test"]
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    w = 0.16
    for i, fs in enumerate(FS_ORDER):
        vals = [hh[(hh.feature_set == fs) & (hh.model == m)].r2_log.iloc[0] for m in tree]
        xs = np.arange(len(tree)) + (i - 2) * (w + 0.015)
        bars = ax.bar(xs, vals, width=w, color=FS_COLOR[fs], label=FS_LABEL[fs],
                      hatch="////" if fs == "leak_control_old_match" else None,
                      edgecolor=SURFACE, linewidth=0)
        if fs in ("cea_only", "leak_control_old_match"):   # chỉ ghi số cho hai cột cần so, tránh chồng chữ
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.01, vn(v, 2), ha="center", va="bottom", fontsize="x-small", color=INK2)
    ax.set_xticks(range(len(tree)), tree)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("R² (log), toàn test hold-out")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, fontsize="small", loc="upper left", bbox_to_anchor=(0, 1.25))
    save(fig, figd / "fig04_r2_by_feature_set.png")

    # ---------------- Hình 5: dự đoán–thực tế và phần dư (cấu hình trình bày) ----------------
    fs, m = PRESENTED
    p = preds[f"{fs}|{m}"].to_numpy()
    yt = preds["y_log"].to_numpy()
    r = hh[(hh.feature_set == fs) & (hh.model == m)].iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.3))
    lo, hi = min(yt.min(), p.min()), max(yt.max(), p.max())
    hb = axs[0].hexbin(yt, p, gridsize=55, bins="log", cmap="Blues", mincnt=1, linewidths=0)
    axs[0].plot([lo, hi], [lo, hi], color=INK2, linewidth=1, linestyle="--")
    axs[0].set_xlabel("log(1 + giá thật)")
    axs[0].set_ylabel("log(1 + giá dự đoán)")
    axs[0].set_title(f"R² (log) = {vn(r.r2_log)}; MAE = {vn(r.mae_sgd, 0)} SGD/tháng", loc="left", fontsize="medium")
    fig.colorbar(hb, ax=axs[0], label="Số giao dịch (thang log)")
    axs[1].hexbin(p, yt - p, gridsize=55, bins="log", cmap="Blues", mincnt=1, linewidths=0)
    axs[1].axhline(0, color=INK2, linewidth=1, linestyle="--")
    axs[1].set_xlabel("log(1 + giá dự đoán)")
    axs[1].set_ylabel("Phần dư (log)")
    axs[1].set_title("Phần dư theo giá dự đoán", loc="left", fontsize="medium")
    fig.suptitle(f"{m}, {FS_LABEL[fs]}, toàn test hold-out n = {vn(len(yt), 0)} "
                 f"({pd.Timestamp(split.test_first[0]):%d/%m/%Y}–{pd.Timestamp(split.test_last[0]):%d/%m/%Y})",
                 x=0.01, ha="left", fontsize="small", color=INK2)
    fig.tight_layout()
    save(fig, figd / "fig05_pred_actual_residual.png")

    # ---------------- Hình 6: permutation importance (cấu hình trình bày) ----------------
    a, b = make_splits(f, cfg)["holdout"]
    Xa, Xb, ya, yb, _ = design(f.iloc[a], f.iloc[b], fs, cfg)
    model = P.models()[m].fit(Xa, ya)
    pi = permutation_importance(model, Xb, yb, n_repeats=10, random_state=SEED, scoring="r2", n_jobs=-1)
    imp = (pd.DataFrame({"feature": FEATURE_SETS[fs], "mean": pi.importances_mean, "sd": pi.importances_std})
             .sort_values("mean", ascending=True))
    imp.sort_values("mean", ascending=False).to_csv(tabd / "t7_permutation_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(imp.feature.map(FEAT_LABEL).fillna(imp.feature), imp["mean"], xerr=imp["sd"], color=SERIES[0], height=0.6,
            error_kw=dict(ecolor=INK2, elinewidth=0.8))
    ax.set_xlabel("Giảm R² (log) khi xáo trộn đặc trưng, TB ± SD 10 lần")
    ax.set_title(f"Permutation importance trên test hold-out — {m}, {FS_LABEL[fs]}", loc="left", fontsize="medium")
    ax.grid(axis="y", visible=False)
    save(fig, figd / "fig06_permutation_importance.png")

    # ---------------- Bảng 8: theo loại hình ----------------
    rows = []
    for r in byp[(byp.model == m)].itertuples():
        rows.append({"Tập đặc trưng": FS_LABEL[r.feature_set], "Loại hình": r.ptype, "n test": vn(r.n, 0),
                     "R² (log)": vn(r.r2_log), "MAE (SGD/tháng)": vn(r.mae_sgd, 0)})
    byp.to_csv(tabd / "t8_holdout_by_ptype.csv", index=False)
    md += [f"## Bảng 7. Hold-out theo loại hình — {m}", "",
           "R² trong từng nhóm đo biến thiên giá BÊN TRONG nhóm, nên thấp hơn R² toàn test.", "",
           md_table(pd.DataFrame(rows)), "",
           f"## Bảng 8. Permutation importance — {m}, {FS_LABEL[fs]}", "",
           md_table(pd.DataFrame({"Đặc trưng": imp.sort_values('mean', ascending=False).feature.map(FEAT_LABEL),
                                  "Giảm R² (log), TB": imp.sort_values('mean', ascending=False)["mean"].map(lambda v: vn(v, 4)),
                                  "SD": imp.sort_values('mean', ascending=False)["sd"].map(lambda v: vn(v, 4))})), ""]

    # ---------------- Bảng 9–10 + Hình 7: phân khúc ----------------
    rows = []
    for r in seg_sel.sort_values(["model", "method", "K"]).itertuples():
        rows.append({"Mô hình": r.model, "Cách gán cụm": METHOD_LABEL[r.method], "K": r.K,
                     "ΔR² (log) TB ± SD qua fold": f"{vn(r.d_r2_mean, 4)} ± {vn(r.d_r2_sd, 4)}"})
    seg_sel.to_csv(tabd / "t9_segmentation_cv.csv", index=False)
    rows2 = []
    for r in seg_hold.sort_values(["model", "oracle", "method", "K"]).itertuples():
        rows2.append({"Mô hình": r.model, "Cách gán cụm": METHOD_LABEL[r.method], "K": r.K,
                      "R² toàn cục": vn(r.r2_log_global), "R² phân khúc": vn(r.r2_log_segmented),
                      "ΔR² (log)": vn(r.d_r2_log, 4), "CI 95% (cụm tòa)": ci(r.d_r2_lo, r.d_r2_hi, 4),
                      "ΔMAE (SGD/tháng)": vn(r.d_mae_sgd, 1), "CI 95% ΔMAE": ci(r.d_mae_lo, r.d_mae_hi, 1),
                      "ΔR² so với toàn cục cùng dòng": vn(getattr(r, "d_r2_log_vs_global_same_rows", np.nan), 4)})
    seg_hold.to_csv(tabd / "t10_segmentation_holdout.csv", index=False)
    md += ["## Bảng 9. Chọn K cho mô hình phân khúc trên CV (phân khúc − toàn cục)", "",
           "Tập đặc trưng CEA-only; cùng cấu hình mô hình cho toàn cục và từng cụm; cụm < 500 dòng train dùng "
           "mô hình toàn cục. K chọn theo R² (log) trung bình lớn nhất qua 5 fold.", "",
           md_table(pd.DataFrame(rows)), "",
           "## Bảng 10. Phân khúc − toàn cục trên hold-out (K đã chọn trên CV)", "",
           "Hàng Oracle dùng giá thật của dòng test để gán cụm: chỉ để mô tả, không triển khai được. "
           "CI chứa 0 nghĩa là chưa có bằng chứng khác biệt trong thiết kế này.", "",
           md_table(pd.DataFrame(rows2)), ""]

    dep = seg_hold[~seg_hold.oracle]
    orc = seg_hold[seg_hold.oracle]
    short = {"kmeans_covariates": "K-Means đặc trưng", "kmeans_predicted": "K-Means giá dự đoán",
             "bands_predicted": "Dải giá dự đoán", "oracle_true_price": "Oracle"}
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for ax, d, title in [(axs[0], dep, "Gán cụm không cần giá thật"),
                         (axs[1], orc, "Oracle: gán cụm bằng giá thật")]:
        d = d.sort_values(["model", "method", "K"])
        for i, r in enumerate(d.itertuples()):
            col = SERIES[0] if r.model == "Random Forest" else SERIES[1]
            ax.errorbar(r.d_r2_log, i, xerr=[[r.d_r2_log - r.d_r2_lo], [r.d_r2_hi - r.d_r2_log]],
                        fmt="none", ecolor=col, elinewidth=2)
            ax.scatter(r.d_r2_log, i, s=36, color=col, edgecolor=SURFACE, linewidth=1.5, zorder=3)
        mshort = {"Random Forest": "RF", "LightGBM": "LightGBM"}
        ax.set_yticks(range(len(d)), [(f"{mshort[r.model]} · K={r.K}" if r.method == "oracle_true_price"
                                       else f"{mshort[r.model]} · {short[r.method]} · K={r.K}")
                                      for r in d.itertuples()], fontsize="small")
        ax.invert_yaxis()
        ax.axvline(0, color=INK2, linewidth=0.8)
        ax.set_xlabel("ΔR² (log), CI 95%")
        ax.set_title(title, loc="left", fontsize="medium")
        ax.grid(axis="y", visible=False)
    fig.suptitle("ΔR² của mô hình phân khúc so với mô hình toàn cục, toàn test hold-out; K chọn trên CV "
                 "(bên trái); bên phải đường 0 là tốt hơn.", x=0.01, ha="left", fontsize="small", color=INK2)
    fig.tight_layout()
    save(fig, figd / "fig07_segmentation.png")

    (args.out / "tables.md").write_text("\n".join(md), encoding="utf-8")

    # ---------------- CHANGES.md ----------------
    changes = f"""# Thay đổi so với báo cáo Chuyên đề 1 cũ

Sinh ngày {datetime.now():%d/%m/%Y}. Số liệu mới chỉ lấy từ `results_chuyen_de1/`. Số trong báo cáo cũ
chưa truy được về một lần chạy cụ thể nên **không giữ lại**; nếu cần so sánh, ghi rõ là số của giao thức cũ.

| Hạng mục | Báo cáo / pipeline cũ | Chuyên đề 1 hiện tại |
|---|---|---|
| Mẫu | 61.984 dòng (hoặc tập ghép được), lẫn giá bán `New Sale` và thuê phòng; lọc quantile trên toàn bộ dữ liệu | {vn(ms['n'], 0)} giao dịch thuê nguyên căn có ngày ≥ 2018; ngưỡng lọc giá học từ train, test báo cả toàn bộ |
| Ghép tin đăng | `match_data.py` chọn tin theo |psf·diện tích − giá thật| | Khóa `title` = tên tòa, không dùng giá; kiểm tra bất biến đạt; ghép cũ chỉ còn là đối chứng rò rỉ |
| Đặc trưng | Diện tích, số phòng, district, region, tenure lấy từ tin ghép theo giá | CEA-only; thêm cấu trúc tòa và mức giá chào theo `title` làm nhánh so sánh |
| Chia dữ liệu | Theo số dòng (một ngày có thể ở cả hai phía); fold chứa ngày 1925/NaT | Theo ngày nguyên; hold-out cuối chuỗi bị khóa; 5 fold rolling-origin |
| Target encoding | KFold xáo trộn hoặc dòng trước (kể cả cùng ngày); "NIL" là một dự án | Chỉ ngày trước hẳn; test theo batch từ train; "NIL" là thiếu |
| Phân khúc | K-Means trên log-giá thật | Gán cụm không cần giá thật (covariate, giá dự đoán, dải giá); oracle chỉ mô tả; K chọn trên CV |
| Chỉ số | R²/RMSE trên log | R² log và giá, MAE/RMSE SGD/tháng, smearing; CI ghép cặp bootstrap theo cụm tòa |
| Môi trường | `.venv310` (Python 3.10) | `.venv_cd1` (Python 3.12, scipy 1.18.1; sklearn/pandas/numpy giữ nguyên) vì `.venv310` hỏng SciPy trên macOS 27 |
"""
    (args.out / "CHANGES.md").write_text(changes, encoding="utf-8")

    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), matplotlib=matplotlib.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        git=git_commit(script.parents[1]), seed=SEED, presented_config=dict(feature_set=fs, model=m),
        sources={p.relative_to(R).as_posix(): sha256(p) for p in sorted(R.glob("0[1-6]_*/*"))
                 if p.suffix in (".csv", ".json") and p.name != "manifest.json"},
        figures=sorted(p.name for p in figd.glob("*.png")),
        tables=sorted(p.name for p in tabd.glob("*.csv")),
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
