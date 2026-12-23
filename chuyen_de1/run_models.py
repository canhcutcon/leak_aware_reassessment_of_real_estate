"""Chuyên đề 1 — Việc 4: bộ mô hình tối thiểu trên giao thức đã khóa (protocol.py).

Mô hình: baseline trung vị train, hồi quy tuyến tính, và 4 mô hình cây với cấu
hình CỐ ĐỊNH lấy nguyên từ sncs_pipeline.models() (không tìm siêu tham số; cấu
hình cố định không chứng minh thuật toán nào tốt nhất sau tối ưu).
Tập đặc trưng: protocol.FEATURE_SETS. Split: hold-out + 5 fold rolling-origin.

Chỉ số:
  - Thang log: R², MAE, RMSE trên y = log1p(giá).
  - Thang giá (SGD/tháng): biến đổi ngược expm1(ŷ) (≈ trung vị có điều kiện).
    Riêng hold-out thêm bản hiệu chỉnh smearing Duan (1983) [SEMINAL — định nghĩa
    gốc], hệ số ước lượng từ phần dư ngoài mẫu BÊN TRONG train
    (sncs_pipeline.duan_smearing_oof: khớp 80% đầu, phần dư trên 20% sau).
  - Mỗi chỉ số báo trên toàn test và trên các dòng test nằm trong ngưỡng giá học từ train.
  - Hold-out báo thêm theo loại hình (Property Type).

Đầu ra (--out):
  holdout_metrics.csv     mỗi (feature_set, model, population)
  holdout_by_ptype.csv    mỗi (feature_set, model, ptype), toàn test
  cv_folds.csv            mỗi (feature_set, model, fold), toàn test của fold
  cv_summary.csv          mean và SD mẫu (ddof=1) qua các fold thực tế
  predictions_holdout.csv dự đoán ngoài mẫu (thang log) theo vị trí dòng — dùng cho
                          hình và so sánh ghép cặp; không chứa mã định danh
  manifest.json

Chạy (.venv310):
  .venv310/bin/python chuyen_de1/run_models.py \
      --transactions ../random-forest.OLD_BACKUP_20260709/src/storage/predict/transactions_rent_df.csv \
      --enriched     ../random-forest.OLD_BACKUP_20260709/rent_transactions_enriched.csv \
      --audit-dir results_chuyen_de1/01_data_audit \
      --title-dir results_chuyen_de1/02_title_enrichment \
      --protocol-dir results_chuyen_de1/03_protocol \
      --out results_chuyen_de1/04_models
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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sncs_pipeline as P  # noqa: E402
from data_audit import git_commit, sha256  # noqa: E402
from protocol import FEATURE_SETS, SEED, ProtocolConfig, design, load_frame, make_splits  # noqa: E402


class MedianBaseline:
    def fit(self, X, y):
        self.m_ = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.m_)


def model_factories():
    tree = P.models()
    out = {"Median baseline": MedianBaseline, "Linear regression": LinearRegression}
    for name in P.MNAMES:
        out[name] = (lambda _n=name: P.models()[_n])
    assert set(P.MNAMES) <= set(tree)
    return out


def metrics(y_log, p_log, smear=None):
    yt, yp = np.expm1(y_log), np.expm1(p_log)
    out = dict(n=int(len(y_log)),
               r2_log=r2_score(y_log, p_log),
               mae_log=mean_absolute_error(y_log, p_log),
               rmse_log=float(np.sqrt(mean_squared_error(y_log, p_log))),
               r2_price=r2_score(yt, yp),
               mae_sgd=mean_absolute_error(yt, yp),
               rmse_sgd=float(np.sqrt(mean_squared_error(yt, yp))),
               medae_sgd=float(np.median(np.abs(yt - yp))))
    if smear is not None:
        ys = smear * np.exp(p_log) - 1.0
        out.update(smearing_factor=smear,
                   r2_price_smeared=r2_score(yt, ys),
                   mae_sgd_smeared=mean_absolute_error(yt, ys),
                   rmse_sgd_smeared=float(np.sqrt(mean_squared_error(yt, ys))))
    return out


def main():
    ap = argparse.ArgumentParser()
    for a in ("transactions", "enriched", "audit-dir", "title-dir", "protocol-dir", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--feature-sets", default=",".join(FEATURE_SETS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = ProtocolConfig()
    locked = json.loads((args.protocol_dir / "protocol_config.json").read_text(encoding="utf-8"))
    assert locked["protocol"] == json.loads(json.dumps(asdict(cfg))), "Cấu hình lệch với protocol đã khóa"
    checks = json.loads((args.protocol_dir / "checks.json").read_text(encoding="utf-8"))
    assert checks["ALL_PASS"], "Protocol chưa qua kiểm tra rò rỉ"

    f = load_frame(args.transactions, args.enriched, args.audit_dir, args.title_dir)
    splits = make_splits(f, cfg)
    facts = model_factories()
    fsets = [s for s in args.feature_sets.split(",") if s]

    hold, by_pt, folds, preds = [], [], [], {}
    for split_name, (a, b) in splits.items():
        is_hold = split_name == "holdout"
        for fs in fsets:
            Xa, Xb, ya, yb, meta = design(f.iloc[a], f.iloc[b], fs, cfg)
            inr = meta["test_in_train_price_range"].astype(bool)
            if is_hold:
                preds.setdefault("row", meta["test_rows"])
                preds.setdefault("y_log", yb)
                preds.setdefault("ptype", meta["test_ptype"])
                preds.setdefault("in_train_price_range", inr.astype(int))
            for mname, fac in facts.items():
                t0 = time.time()
                m = fac().fit(Xa, ya)
                p = m.predict(Xb)
                fit_s = time.time() - t0
                base = dict(feature_set=fs, model=mname, split=split_name,
                            n_train=len(ya), n_features=Xa.shape[1], fit_seconds=round(fit_s, 2))
                if is_hold:
                    sm = P.duan_smearing_oof(fac, Xa, ya)
                    hold.append({**base, "population": "all_test", **metrics(yb, p, sm)})
                    hold.append({**base, "population": "in_train_price_range",
                                 **metrics(yb[inr], p[inr], sm)})
                    for pt in pd.unique(meta["test_ptype"]):
                        k = meta["test_ptype"] == pt
                        if k.sum() >= 20:
                            by_pt.append({**base, "ptype": pt, **metrics(yb[k], p[k])})
                    preds[f"{fs}|{mname}"] = p
                else:
                    folds.append({**base, **metrics(yb, p)})
                print(f"[{split_name}] {fs:24s} {mname:18s} R2log={r2_score(yb, p):.4f} "
                      f"({fit_s:.1f}s)", flush=True)

    hold = pd.DataFrame(hold)
    hold.to_csv(args.out / "holdout_metrics.csv", index=False)
    pd.DataFrame(by_pt).to_csv(args.out / "holdout_by_ptype.csv", index=False)
    folds = pd.DataFrame(folds)
    folds.to_csv(args.out / "cv_folds.csv", index=False)
    num = ["r2_log", "mae_log", "rmse_log", "r2_price", "mae_sgd", "rmse_sgd", "medae_sgd"]
    summ = folds.groupby(["feature_set", "model"])[num].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ.insert(0, "n_folds", folds.groupby(["feature_set", "model"]).size())
    summ.reset_index().to_csv(args.out / "cv_summary.csv", index=False)
    pd.DataFrame(preds).to_csv(args.out / "predictions_holdout.csv", index=False)

    script = Path(__file__).resolve()
    import lightgbm, xgboost, catboost, sklearn  # noqa: E401
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(),
        versions=dict(pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                      xgboost=xgboost.__version__, lightgbm=lightgbm.__version__,
                      catboost=catboost.__version__),
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        sncs_pipeline_sha256=sha256(Path(P.__file__)),
        protocol_sha256=sha256(HERE / "protocol.py"),
        git=git_commit(script.parents[1]), seed=SEED, protocol=asdict(cfg),
        model_configs={k: repr(v) for k, v in P.models().items()},
        feature_sets={k: FEATURE_SETS[k] for k in fsets},
        smearing="Duan (1983), hệ số từ phần dư ngoài mẫu trong train (80/20 theo thời gian); chỉ hold-out",
        outputs=["holdout_metrics.csv", "holdout_by_ptype.csv", "cv_folds.csv",
                 "cv_summary.csv", "predictions_holdout.csv"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
