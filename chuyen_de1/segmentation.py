"""Chuyên đề 1 — Việc 5: kiểm tra giả thuyết phân khúc.

Mô hình phân khúc = một mô hình riêng cho mỗi cụm, CÙNG cấu hình với mô hình toàn
cục (sncs_pipeline.models()), điều phối cứng: mỗi dòng test được dự đoán bởi mô
hình của cụm nó. Cụm có < MIN_SEG dòng train dùng mô hình toàn cục.

Cách gán cụm (đều fit trên train của từng split):
  A  kmeans_covariates  K-Means trên covariate chuẩn hóa: floor_num, project_missing,
                        te_project, te_postal, te_sector, one-hot loại hình.
                        TE là giá LỊCH SỬ của giao dịch khác — có sẵn khi dự đoán.
  B  kmeans_predicted   K-Means 1 chiều trên log-giá DỰ ĐOÁN của mô hình toàn cục.
                        Nhãn của dòng train lấy từ dự đoán ngoài mẫu THEO THỜI GIAN
                        (sửa review R03, 27/10/2026): chia train thành INNER_BLOCKS khối
                        ngày liên tiếp; khối b được dự đoán bởi mô hình học trên các khối
                        < b, với đặc trưng dựng lại từ dữ liệu thô bằng protocol.design()
                        (lọc giá, TE theo ngày, điền khuyết, mã danh mục khớp riêng trên
                        inner-train). Khối đầu không có dự đoán hợp lệ → không gán cụm và
                        không dùng để huấn luyện mô hình cụm. Test dùng dự đoán của mô
                        hình toàn cục fit trên toàn train.
  C  bands_predicted    Dải giá đặt ngưỡng thủ công: phân vị đều của log-giá dự đoán
                        (cùng nguồn với B) — đối chứng "không cần K-Means".
  D  oracle_true_price  K-Means trên log-giá THẬT, kể cả ở test. Cần biết giá trước khi
                        dự đoán → chỉ mô tả, không dùng chọn K, không phải mô hình triển khai.

Chọn K ∈ {2,3,4,5} cho A/B/C theo R² log trung bình qua 5 fold CV (chỉ phần dev).
Hold-out (đã khóa) chỉ đánh giá K đã chọn; D báo mọi K trên hold-out, gắn nhãn oracle.
So sánh ghép cặp phân khúc − toàn cục trên cùng dòng test, bootstrap theo cụm tòa/dự án.

Chạy (.venv_cd1):
  python chuyen_de1/segmentation.py --transactions ... --enriched ... \
      --audit-dir results_chuyen_de1/01_data_audit --title-dir results_chuyen_de1/02_title_enrichment \
      --out results_chuyen_de1/06_segmentation
"""
import argparse
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sncs_pipeline as P  # noqa: E402
from data_audit import git_commit, sha256  # noqa: E402
from paired_compare import B, boot_indices, r2, stats  # noqa: E402
from protocol import FEATURE_SETS, SEED, ProtocolConfig, day_blocks, design, load_frame, make_splits  # noqa: E402

FEATURE_SET = "cea_only"
MODELS = ["Random Forest", "LightGBM"]
KS = [2, 3, 4, 5]
MIN_SEG = 500
COV_COLS = ["floor_num", "project_missing", "te_project", "te_postal", "te_sector"]
METHODS = ["kmeans_covariates", "kmeans_predicted", "bands_predicted"]


INNER_BLOCKS = 6


def temporal_oof(f_train_raw, train_rows, model_name, cfg):
    """Dự đoán ngoài mẫu theo thời gian cho các dòng train (thứ tự = train_rows); NaN ở khối đầu.

    Mỗi inner-split dựng lại đặc trưng từ dữ liệu thô bằng protocol.design(), nên TE, điền khuyết,
    mã danh mục và ngưỡng lọc giá chỉ học từ inner-train; giá của inner-validation không đi vào
    đặc trưng của inner-train.
    """
    tr = f_train_raw.sort_values(["_d", "row"], kind="mergesort")
    blk = day_blocks(tr["_d"], INNER_BLOCKS).to_numpy()
    oof = pd.Series(np.nan, index=tr["row"].to_numpy())
    for b in range(1, INNER_BLOCKS):
        Xi, Xv, yi, _, mi = design(tr[blk < b], tr[blk == b], FEATURE_SET, cfg)
        m = P.models()[model_name].fit(Xi, yi)
        oof.loc[mi["test_rows"]] = m.predict(Xv)
    return oof.reindex(train_rows).to_numpy()


def assign(method, k, ctx):
    """Trả về nhãn cụm (train, test). Không dùng y của test, trừ oracle."""
    if method == "kmeans_covariates":
        cols = [FEATURE_SETS[FEATURE_SET].index(c) for c in COV_COLS]
        pt = FEATURE_SETS[FEATURE_SET].index("ptype_e")
        def mat(X):
            oh = np.stack([(X[:, pt] == v).astype(float) for v in ctx["ptype_levels"]], axis=1)
            return np.hstack([X[:, cols], oh])
        sc = StandardScaler().fit(mat(ctx["Xa"]))
        km = KMeans(k, n_init=10, random_state=SEED).fit(sc.transform(mat(ctx["Xa"])))
        return km.labels_, km.predict(sc.transform(mat(ctx["Xb"])))
    if method in ("kmeans_predicted", "bands_predicted"):
        has = ctx["has_oof"]
        la = np.full(len(ctx["oof"]), -1)          # -1 = khối đầu, không có dự đoán hợp lệ
        z = ctx["oof"][has]
        if method == "kmeans_predicted":
            km = KMeans(k, n_init=10, random_state=SEED).fit(z.reshape(-1, 1))
            la[has] = km.labels_
            return la, km.predict(ctx["pglob"].reshape(-1, 1))
        cuts = np.quantile(z, np.linspace(0, 1, k + 1)[1:-1])
        la[has] = np.searchsorted(cuts, z)
        return la, np.searchsorted(cuts, ctx["pglob"])
    if method == "oracle_true_price":
        km = KMeans(k, n_init=10, random_state=SEED).fit(ctx["ya"].reshape(-1, 1))
        return km.labels_, km.predict(ctx["yb"].reshape(-1, 1))
    raise ValueError(method)


def segmented_predict(model_name, la, lb, ctx):
    p = ctx["pglob"].copy()
    used = 0
    for c in np.unique(la[la >= 0]):
        tr = la == c
        te = lb == c
        if tr.sum() < MIN_SEG or te.sum() == 0:
            continue
        m = P.models()[model_name].fit(ctx["Xa"][tr], ctx["ya"][tr])
        p[te] = m.predict(ctx["Xb"][te])
        used += 1
    return p, used


def run_split(f, a, b, cfg, methods_ks, rows, preds=None, split_name=""):
    Xa, Xb, ya, yb, meta = design(f.iloc[a], f.iloc[b], FEATURE_SET, cfg)
    ptype_levels = np.unique(Xa[:, FEATURE_SETS[FEATURE_SET].index("ptype_e")])
    for mname in MODELS:
        t0 = time.time()
        g = P.models()[mname].fit(Xa, ya)
        pglob = g.predict(Xb)
        oof = temporal_oof(f.iloc[a], meta["train_rows"], mname, cfg)
        ctx = dict(Xa=Xa, Xb=Xb, ya=ya, yb=yb, pglob=pglob, ptype_levels=ptype_levels,
                   oof=oof, has_oof=np.isfinite(oof))
        base_r2 = r2(yb, pglob)
        # Mốc phụ: mô hình toàn cục học trên CÙNG các dòng có OOF (nhánh B/C không dùng khối đầu)
        g_same = P.models()[mname].fit(Xa[ctx["has_oof"]], ya[ctx["has_oof"]]).predict(Xb)
        r2_same = r2(yb, g_same)
        if preds is not None:
            preds[f"global|{mname}"] = pglob
        for method, ks in methods_ks.items():
            for k in ks:
                la, lb = assign(method, k, ctx)
                p, used = segmented_predict(mname, la, lb, ctx)
                sizes = np.bincount(la[la >= 0], minlength=k)
                uses_oof = method in ("kmeans_predicted", "bands_predicted")
                rows.append(dict(split=split_name, model=mname, method=method, K=k,
                                 r2_log_global=base_r2, r2_log_segmented=r2(yb, p),
                                 d_r2_log=r2(yb, p) - base_r2,
                                 train_rows_without_label=int((la < 0).sum()),
                                 r2_log_global_same_rows=r2_same if uses_oof else np.nan,
                                 d_r2_log_vs_global_same_rows=(r2(yb, p) - r2_same) if uses_oof else np.nan,
                                 mae_sgd_global=float(np.mean(np.abs(np.expm1(yb) - np.expm1(pglob)))),
                                 mae_sgd_segmented=float(np.mean(np.abs(np.expm1(yb) - np.expm1(p)))),
                                 segments_with_own_model=used, min_train_segment=int(sizes.min()),
                                 train_segment_sizes=" ".join(map(str, sizes))))
                if preds is not None:
                    preds[f"{method}|K{k}|{mname}"] = p
        print(f"[{split_name}] {mname} xong ({time.time() - t0:.0f}s)", flush=True)
    return yb, meta


def main():
    ap = argparse.ArgumentParser()
    for a in ("transactions", "enriched", "audit-dir", "title-dir", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = ProtocolConfig()
    rng = np.random.default_rng(SEED)

    f = load_frame(args.transactions, args.enriched, args.audit_dir, args.title_dir)
    splits = make_splits(f, cfg)

    # ---- 1. chọn K trên CV ----
    cv_rows = []
    for name, (a, b) in splits.items():
        if name != "holdout":
            run_split(f, a, b, cfg, {m: KS for m in METHODS}, cv_rows, split_name=name)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(args.out / "cv_by_fold.csv", index=False)
    sel = (cv.groupby(["model", "method", "K"])
             .agg(d_r2_mean=("d_r2_log", "mean"), d_r2_sd=("d_r2_log", "std"),
                  r2_seg_mean=("r2_log_segmented", "mean"), n_folds=("d_r2_log", "size"))
             .reset_index())
    sel.to_csv(args.out / "cv_selection.csv", index=False)
    chosen = (sel.sort_values(["model", "method", "r2_seg_mean", "K"], ascending=[True, True, False, True])
                 .groupby(["model", "method"]).head(1))
    chosen_k = {(r.model, r.method): int(r.K) for r in chosen.itertuples()}
    print("K đã chọn:", chosen_k, flush=True)

    # ---- 2. hold-out: K đã chọn + oracle mọi K ----
    a, b = splits["holdout"]
    hold_rows, preds = [], {}
    methods_ks = {m: sorted({chosen_k[(mm, m)] for mm in MODELS}) for m in METHODS}
    methods_ks["oracle_true_price"] = KS
    yb, meta = run_split(f, a, b, cfg, methods_ks, hold_rows, preds, "holdout")
    hold = pd.DataFrame(hold_rows)
    hold["chosen_on_cv"] = [(r.method == "oracle_true_price") or chosen_k[(r.model, r.method)] == r.K
                            for r in hold.itertuples()]
    hold = hold[hold["chosen_on_cv"]].drop(columns="chosen_on_cv")
    hold["oracle"] = hold["method"] == "oracle_true_price"

    # ---- 3. CI ghép cặp phân khúc − toàn cục (cụm tòa) ----
    fr = f.iloc[b].reset_index(drop=True)
    assert (fr["row"].to_numpy() == meta["test_rows"]).all()
    cl = fr["project"].fillna("POSTAL_" + fr["postal"].fillna("NA")).to_numpy()
    draws = [boot_indices(cl, rng) for _ in range(B)]
    ci = []
    for r in hold.itertuples():
        pa, pb = preds[f"{r.method}|K{r.K}|{r.model}"], preds[f"global|{r.model}"]
        bs = np.array([stats(yb[i], pa[i], pb[i]) for i in draws])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        ci.append(dict(d_r2_lo=lo[0], d_r2_hi=hi[0], d_mae_lo=lo[1], d_mae_hi=hi[1],
                       d_mae_sgd=r.mae_sgd_segmented - r.mae_sgd_global))
    hold = pd.concat([hold.reset_index(drop=True), pd.DataFrame(ci)], axis=1)
    hold.to_csv(args.out / "holdout_segmented_vs_global.csv", index=False)
    pd.DataFrame({"row": meta["test_rows"], "y_log": yb, **preds}).to_csv(
        args.out / "predictions_holdout_segmentation.csv", index=False)

    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        protocol_sha256=sha256(HERE / "protocol.py"), git=git_commit(script.parents[1]),
        seed=SEED, protocol=asdict(cfg), feature_set=FEATURE_SET, models=MODELS, Ks=KS,
        min_segment_train_rows=MIN_SEG, covariate_cluster_cols=COV_COLS + ["one-hot ptype"],
        chosen_K={f"{k[0]}|{k[1]}": v for k, v in chosen_k.items()},
        selection_rule="max mean R² log (segmented) over 5 CV folds; tie → smaller K",
        bootstrap=dict(reps=B, unit="project, fallback postal"),
        oof_scheme=(f"rolling-origin bên trong train, {INNER_BLOCKS} khối ngày; khối b dự đoán bởi mô hình học "
                    "trên khối < b, đặc trưng dựng lại bằng protocol.design(); khối đầu không gán cụm "
                    "(sửa review R03; bản trước dùng KFold xáo trộn trên ma trận đã mã hóa)"),
        outputs=["cv_by_fold.csv", "cv_selection.csv", "holdout_segmented_vs_global.csv",
                 "predictions_holdout_segmentation.csv"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(hold[["model", "method", "K", "r2_log_global", "r2_log_segmented", "d_r2_log",
                "d_r2_lo", "d_r2_hi", "d_mae_sgd", "d_mae_lo", "d_mae_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
