"""Chuyên đề 1 — So sánh ghép cặp giữa các điều kiện thông tin (mục 2 và mục 4).

Đọc dự đoán hold-out đã lưu của run_models.py; KHÔNG huấn luyện lại.
Mỗi so sánh dùng CÙNG các dòng test và CÙNG mô hình:
  cea_struct             − cea_only
  cea_struct_price       − cea_only
  cea_struct_price       − cea_struct
  leak_control_old_match − cea_only      (đối chứng rò rỉ, không phải mô hình triển khai)
  control_random_pick    − cea_only      (cùng ứng viên/cột như ghép cũ, chọn tin ngẫu nhiên)
  leak_control_old_match − control_random_pick   (chỉ khác quy tắc chọn tin: theo giá vs ngẫu nhiên)

Chỉ số: ΔR² (thang log) và ΔMAE (SGD/tháng, expm1 không hiệu chỉnh smearing).
ΔMAE < 0 nghĩa là nhánh thứ nhất sai số nhỏ hơn.

CI 95% percentile, hai kiểu bootstrap:
  row      — lấy mẫu lại từng dòng (giả định dòng độc lập)
  cluster  — lấy mẫu lại theo tòa/dự án (khóa project; dòng thiếu project dùng postal),
             tính đến phụ thuộc giữa các giao dịch cùng tòa. Chưa tính phụ thuộc thời gian.
Quần thể: toàn test, chỉ Condominium/Apartments, chỉ dòng ghép được tin đăng theo title.
Nếu CI chứa 0: "chưa có bằng chứng khác biệt trong thiết kế này" — không phải bằng chứng tương đương.

Chạy (.venv_cd1):
  python chuyen_de1/paired_compare.py --transactions ... --enriched ... \
      --audit-dir results_chuyen_de1/01_data_audit --title-dir results_chuyen_de1/02_title_enrichment \
      --models-dir results_chuyen_de1/04_models --out results_chuyen_de1/05_paired
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from data_audit import git_commit, sha256  # noqa: E402
from protocol import SEED, load_frame  # noqa: E402

PAIRS = [("cea_struct", "cea_only"), ("cea_struct_price", "cea_only"),
         ("cea_struct_price", "cea_struct"), ("leak_control_old_match", "cea_only"),
         # Review R06: tách riêng phần do chọn tin theo giá — cùng ứng viên, cùng cột, chỉ đổi quy tắc chọn
         ("control_random_pick", "cea_only"), ("leak_control_old_match", "control_random_pick")]
MODELS = ["Random Forest", "XGBoost", "LightGBM", "CatBoost"]
B = 2000


def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def stats(y, pa, pb):
    ya = np.expm1(y)
    return (r2(y, pa) - r2(y, pb),
            np.mean(np.abs(ya - np.expm1(pa))) - np.mean(np.abs(ya - np.expm1(pb))))


def boot_indices(clusters, rng):
    """Một lần bootstrap theo cụm: chọn lại cụm có hoàn lại, lấy mọi dòng của cụm."""
    codes, uniq = pd.factorize(clusters)
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(codes))
    pick = rng.integers(0, len(uniq), len(uniq))
    return np.concatenate([order[starts[c]:ends[c]] for c in pick])


def main():
    ap = argparse.ArgumentParser()
    for a in ("transactions", "enriched", "audit-dir", "title-dir", "models-dir", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    pr = pd.read_csv(args.models_dir / "predictions_holdout.csv")
    f = load_frame(args.transactions, args.enriched, args.audit_dir, args.title_dir).set_index("row")
    info = f.loc[pr["row"], ["project", "postal", "listing_matched", "ptype"]].reset_index(drop=True)
    assert (info["ptype"].values == pr["ptype"].values).all(), "Dự đoán và khung dữ liệu lệch dòng"
    cluster = info["project"].fillna("POSTAL_" + info["postal"].fillna("NA")).to_numpy()

    pops = {"all_test": np.ones(len(pr), bool),
            "condo": (pr["ptype"] == "Condominium/Apartments").to_numpy(),
            "title_matched": (info["listing_matched"] == 1).to_numpy()}
    y = pr["y_log"].to_numpy()

    rows = []
    for pop, mask in pops.items():
        idx_all = np.flatnonzero(mask)
        cl = cluster[idx_all]
        # Dùng CÙNG các lần lấy mẫu cho mọi (cặp, mô hình) trong một quần thể
        row_draws = [rng.integers(0, len(idx_all), len(idx_all)) for _ in range(B)]
        cl_draws = [boot_indices(cl, rng) for _ in range(B)]
        for m in MODELS:
            for a, b in PAIRS:
                pa = pr[f"{a}|{m}"].to_numpy()[idx_all]
                pb = pr[f"{b}|{m}"].to_numpy()[idx_all]
                yy = y[idx_all]
                d_r2, d_mae = stats(yy, pa, pb)
                rec = dict(population=pop, n=len(idx_all), n_clusters=len(np.unique(cl)),
                           model=m, comparison=f"{a} − {b}", d_r2_log=d_r2, d_mae_sgd=d_mae)
                for kind, draws in (("row", row_draws), ("cluster", cl_draws)):
                    bs = np.array([stats(yy[i], pa[i], pb[i]) for i in draws])
                    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
                    rec.update({f"d_r2_{kind}_lo": lo[0], f"d_r2_{kind}_hi": hi[0],
                                f"d_mae_{kind}_lo": lo[1], f"d_mae_{kind}_hi": hi[1]})
                rows.append(rec)
                print(f"{pop:13s} {m:14s} {a} − {b}: dR2={d_r2:+.4f} "
                      f"[{rec['d_r2_cluster_lo']:+.4f}, {rec['d_r2_cluster_hi']:+.4f}] "
                      f"dMAE={d_mae:+.1f} [{rec['d_mae_cluster_lo']:+.1f}, {rec['d_mae_cluster_hi']:+.1f}]",
                      flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(args.out / "paired_comparisons.csv", index=False)
    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        git=git_commit(script.parents[1]), seed=SEED, bootstrap_reps=B,
        predictions=dict(path=str(args.models_dir / "predictions_holdout.csv"),
                         sha256=sha256(args.models_dir / "predictions_holdout.csv")),
        cluster_key="project; nếu thiếu thì postal",
        outputs=["paired_comparisons.csv"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
