"""Chuyên đề 1 — Việc 3: khóa chia dữ liệu, encoding và tiền xử lý.

Module này định nghĩa giao thức dùng chung cho mọi thực nghiệm ở việc 4–5;
chạy trực tiếp thì chỉ dựng split, dựng đặc trưng và kiểm tra rò rỉ —
KHÔNG huấn luyện mô hình.

Quy tắc đã khóa (EXPERIMENT_PLAN_CHUYENDE1_20261027.md, mục 3):
  - Mẫu chính lấy từ manifest của data_audit.py (Whole Rental, giá > 0, ngày >= 2018).
  - Hold-out = khoảng 20% số dòng ở cuối chuỗi thời gian, cắt theo NGÀY NGUYÊN.
    Hold-out bị khóa: mọi lựa chọn (K, cấu hình, nhánh ghép) chỉ dùng phần dev.
  - Rolling-origin CV trên phần dev: chia dev thành n_folds+1 khối ngày liên tiếp
    có số dòng xấp xỉ nhau; fold i huấn luyện trên khối 0..i, kiểm tra trên khối i+1.
  - Target encoding trong train chỉ dùng các NGÀY TRƯỚC HẲN (không dùng giao dịch
    cùng ngày vì dữ liệu không có giờ). Test được mã hóa theo batch bằng thống kê
    của toàn bộ train; không cập nhật bằng giá thật của test.
  - Khóa dự án "NIL"/rỗng là giá trị thiếu, không phải một dự án.
  - Bảng mã category, median điền khuyết và ngưỡng lọc giá chỉ học từ train.
    Ngưỡng lọc giá (nếu bật) chỉ loại dòng TRAIN; test giữ nguyên và có cờ
    `in_train_price_range` để báo cáo cả trên toàn test.

Chạy (.venv310):
  .venv310/bin/python chuyen_de1/protocol.py \
      --transactions ../random-forest.OLD_BACKUP_20260709/src/storage/predict/transactions_rent_df.csv \
      --enriched     ../random-forest.OLD_BACKUP_20260709/rent_transactions_enriched.csv \
      --audit-dir results_chuyen_de1/01_data_audit \
      --title-dir results_chuyen_de1/02_title_enrichment \
      --out results_chuyen_de1/03_protocol
"""
import argparse
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_audit import git_commit, parse_date, sha256  # noqa: E402
from title_enrichment import BAD_KEYS, norm_key  # noqa: E402

SEED = 42


@dataclass(frozen=True)
class ProtocolConfig:
    test_frac: float = 0.2
    n_folds: int = 5
    te_keys: tuple = (("project", 5.0), ("postal", 5.0), ("sector", 10.0))
    price_filter: str = "train_quantile"      # "train_quantile" | "none"
    price_q: tuple = (0.005, 0.995)


# Bảng postal sector -> district D01–D28: công khai, tất định, độc lập target.
# Cùng bảng với cea_only_pipeline._SECTOR_TO_DISTRICT.
_SECTOR_TO_DISTRICT = {
    **dict.fromkeys(["01", "02", "03", "04", "05", "06"], 1), **dict.fromkeys(["07", "08"], 2),
    **dict.fromkeys(["14", "15", "16"], 3), **dict.fromkeys(["09", "10"], 4),
    **dict.fromkeys(["11", "12", "13"], 5), "17": 6, **dict.fromkeys(["18", "19"], 7),
    **dict.fromkeys(["20", "21"], 8), **dict.fromkeys(["22", "23"], 9),
    **dict.fromkeys(["24", "25", "26", "27"], 10), **dict.fromkeys(["28", "29", "30"], 11),
    **dict.fromkeys(["31", "32", "33"], 12), **dict.fromkeys(["34", "35", "36", "37"], 13),
    **dict.fromkeys(["38", "39", "40", "41"], 14), **dict.fromkeys(["42", "43", "44", "45"], 15),
    **dict.fromkeys(["46", "47", "48"], 16), **dict.fromkeys(["49", "50", "81"], 17),
    **dict.fromkeys(["51", "52"], 18), **dict.fromkeys(["55", "56", "57"], 19),
    **dict.fromkeys(["53", "54"], 20), **dict.fromkeys(["58", "59"], 21),
    **dict.fromkeys(["60", "61", "62", "63", "64"], 22), **dict.fromkeys(["65", "66", "67", "68"], 23),
    **dict.fromkeys(["69", "70", "71"], 24), **dict.fromkeys(["72", "73"], 25),
    **dict.fromkeys(["77", "78"], 26), **dict.fromkeys(["75", "76"], 27),
    **dict.fromkeys(["79", "80"], 28),
}

# ---- tập đặc trưng theo điều kiện thông tin ----
CEA = ["floor_num", "year", "msin", "mcos", "days", "ptype_e", "pdistrict",
       "project_missing", "te_project", "te_postal", "te_sector",
       "cnt_project", "cnt_postal"]
STRUCT = ["listing_matched", "lst_n", "lst_floorArea_med", "lst_bedrooms_med",
          "lst_bathrooms_med", "lst_district_e", "lst_region_e", "lst_tenure_e"]
PRICE_LEVEL = ["lst_psf_med", "lst_price_med"]
OLD_MATCH = ["old_matched", "old_floorArea", "old_bedrooms", "old_bathrooms",
             "old_region_e", "old_tenure_e"]
RND_MATCH = ["rnd_matched", "rnd_floorArea", "rnd_bedrooms", "rnd_bathrooms",
             "rnd_region_e", "rnd_tenure_e"]
FEATURE_SETS = {
    "cea_only": CEA,
    "cea_struct": CEA + STRUCT,
    "cea_struct_price": CEA + STRUCT + PRICE_LEVEL,
    # Đối chứng rò rỉ: thuộc tính tin đăng chọn bằng |psf*floorArea − giá thật|
    # (đã bỏ psf, giống nhãn "WITHOUT psf" cũ). KHÔNG phải mô hình triển khai.
    "leak_control_old_match": CEA + OLD_MATCH,
    # Đối chứng tách riêng phần rò rỉ (review R06): CÙNG tập ứng viên và CÙNG cột như ghép cũ,
    # chỉ đổi quy tắc chọn tin sang chọn ngẫu nhiên, không đọc giá (random_match_control.py).
    "control_random_pick": CEA + RND_MATCH,
}
CAT_COLS = {"ptype_e": "ptype", "lst_district_e": "lst_district", "lst_region_e": "lst_region",
            "lst_tenure_e": "lst_tenure", "old_region_e": "old_region", "old_tenure_e": "old_tenure",
            "rnd_region_e": "rnd_region", "rnd_tenure_e": "rnd_tenure"}


# =========================================================================
# 1. NẠP MẪU CHÍNH
# =========================================================================
def norm_postal(s: pd.Series) -> pd.Series:
    p = s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    p = p.where(p.str.fullmatch(r"\d{5,6}"))
    return p.str.zfill(6)


def load_frame(tx_path, enriched_path, audit_dir, title_dir, control_dir=None) -> pd.DataFrame:
    """control_dir mặc định: thư mục anh em `02b_random_pick_control` của title_dir."""
    am = json.loads((Path(audit_dir) / "manifest.json").read_text(encoding="utf-8"))
    audit = json.loads((Path(audit_dir) / "data_audit.json").read_text(encoding="utf-8"))
    tx = pd.read_csv(tx_path, low_memory=False, dtype={"Postal Code": str, "Floor": str})
    en = pd.read_csv(enriched_path, low_memory=False, dtype={"Postal Code": str, "Floor": str})
    tf = pd.read_csv(Path(title_dir) / "title_features_by_row.csv", low_memory=False)
    assert len(tx) == len(en) == len(tf), "Số dòng giao dịch / enriched / title không khớp"

    price = pd.to_numeric(tx["Transaction Price"], errors="coerce")
    d = tx["Transaction Date"].apply(parse_date).dt.normalize()
    s_main = ((price > 0) & d.notna() & (d >= pd.Timestamp(am["min_date"]))
              & tx["Sale/Rental Type"].isin(am["rental_types"]))
    assert int(s_main.sum()) == audit["main_sample"]["n"], "Mẫu chính lệch với data_audit"
    assert (tf["in_main_sample"].values == s_main.astype(int).values).all(), \
        "Mẫu chính lệch với title_enrichment"

    f = pd.DataFrame({"row": np.arange(len(tx)), "_d": d, "price": price})
    f["y"] = np.log1p(f["price"])
    f["ptype"] = tx["Property Type"]
    f["floor_num"] = pd.to_numeric(tx["Floor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    f["postal"] = norm_postal(tx["Postal Code"])
    f["sector"] = f["postal"].str[:2]
    f["pdistrict"] = f["sector"].map(_SECTOR_TO_DISTRICT)
    proj = norm_key(tx["Project Name"])
    f["project"] = proj.where(~proj.isin(BAD_KEYS))
    f["project_missing"] = f["project"].isna().astype(int)

    for c in ["listing_matched"] + STRUCT[1:5] + PRICE_LEVEL:
        f[c] = tf[c.replace("_e", "")] if c in tf else tf[c]
    for c in ["lst_district", "lst_region", "lst_tenure"]:
        f[c] = tf[c]

    old = en[["floorArea", "bedrooms", "bathrooms", "region", "tenure"]].copy()
    for c in ["floorArea", "bedrooms", "bathrooms"]:
        old[c] = pd.to_numeric(old[c], errors="coerce")
    old.loc[old["bedrooms"] < 0, "bedrooms"] = np.nan
    f["old_matched"] = en[["floorArea", "bedrooms", "bathrooms", "district"]].notna().any(axis=1).astype(int)
    for c in old.columns:
        f["old_" + c] = old[c].values

    cdir = Path(control_dir) if control_dir else Path(title_dir).parent / "02b_random_pick_control"
    rnd = pd.read_csv(cdir / "random_pick_features_by_row.csv", low_memory=False)
    assert len(rnd) == len(tx) and (rnd["row"].values == np.arange(len(tx))).all()
    for c in rnd.columns.drop("row"):
        f[c] = rnd[c].values

    f = f[s_main.values].sort_values(["_d", "row"], kind="mergesort").reset_index(drop=True)
    return f


# =========================================================================
# 2. CHIA THEO NGÀY NGUYÊN
# =========================================================================
def day_blocks(days: pd.Series, n_blocks: int) -> pd.Series:
    """Gán mỗi NGÀY vào một khối liên tiếp theo tỷ lệ dòng tích lũy trước ngày đó."""
    cnt = days.value_counts().sort_index()
    before = (cnt.cumsum() - cnt) / cnt.sum()
    blk = np.minimum((before * n_blocks).astype(int), n_blocks - 1)
    return days.map(blk)


def make_splits(f: pd.DataFrame, cfg: ProtocolConfig):
    cnt = f["_d"].value_counts().sort_index()
    before = (cnt.cumsum() - cnt) / cnt.sum()
    test_start = before.index[before >= 1 - cfg.test_frac][0]
    dev_idx = np.flatnonzero(f["_d"] < test_start)
    test_idx = np.flatnonzero(f["_d"] >= test_start)
    splits = {"holdout": (dev_idx, test_idx)}
    blk = day_blocks(f["_d"].iloc[dev_idx], cfg.n_folds + 1).to_numpy()
    for i in range(cfg.n_folds):
        splits[f"cv{i + 1}"] = (dev_idx[blk <= i], dev_idx[blk == i + 1])
    return splits


def describe_split(f, tr_idx, te_idx):
    a, b = f["_d"].iloc[tr_idx], f["_d"].iloc[te_idx]
    return dict(n_train=int(len(tr_idx)), n_test=int(len(te_idx)),
                train_first=str(a.min().date()), train_last=str(a.max().date()),
                test_first=str(b.min().date()), test_last=str(b.max().date()),
                train_days=int(a.nunique()), test_days=int(b.nunique()))


# =========================================================================
# 3. TARGET ENCODING PAST-ONLY THEO NGÀY
# =========================================================================
def te_train_prior_days(key: pd.Series, y: np.ndarray, day: pd.Series, smoothing: float):
    """Mã hóa mỗi dòng train bằng các dòng có ngày NHỎ HƠN HẲN.

    Trả về (enc, cnt). Khóa thiếu -> NaN. Ngày đầu tiên của train (chưa có
    quá khứ) -> NaN; điền khuyết sau bằng median học từ train.
    """
    d = pd.DataFrame({"k": key.values, "y": np.asarray(y, float), "day": day.values})
    # shift(1) thay vì "cumsum − ngày hiện tại": giá của ngày hiện tại không bao giờ
    # đi vào phép tính, kể cả qua sai số làm tròn.
    g_day = d.groupby("day")["y"].agg(["sum", "count"]).sort_index()
    g_prev = g_day.cumsum().shift(1).fillna(0)
    gmean_prev = (g_prev["sum"] / g_prev["count"].replace(0, np.nan))
    prior = d["day"].map(gmean_prev).to_numpy()

    kd = d.dropna(subset=["k"]).groupby(["k", "day"])["y"].agg(["sum", "count"]).sort_index()
    kprev = kd.groupby(level=0).cumsum().groupby(level=0).shift(1).fillna(0)
    idx = pd.MultiIndex.from_arrays([d["k"], d["day"]])
    ksum = kprev["sum"].reindex(idx).to_numpy()
    kcnt = kprev["count"].reindex(idx).to_numpy()
    enc = (ksum + smoothing * prior) / (kcnt + smoothing)
    miss = d["k"].isna().to_numpy()
    enc[miss] = np.nan
    kcnt = np.where(miss, np.nan, kcnt)
    return enc, kcnt


def te_test_batch(key_tr, y_tr, key_te, smoothing):
    """Test theo batch: thống kê của TOÀN BỘ train (mọi ngày train < mọi ngày test)."""
    gmean = float(np.mean(y_tr))
    g = pd.DataFrame({"k": key_tr.values, "y": np.asarray(y_tr, float)}).dropna().groupby("k")["y"]
    s, c = g.sum(), g.count()
    ks, kc = key_te.map(s).fillna(0).to_numpy(), key_te.map(c).fillna(0).to_numpy()
    enc = (ks + smoothing * gmean) / (kc + smoothing)
    miss = key_te.isna().to_numpy()
    enc[miss] = np.nan
    kc = np.where(miss, np.nan, kc)
    return enc, kc


# =========================================================================
# 4. DỰNG MA TRẬN THIẾT KẾ CHO MỘT CẶP (train, test)
# =========================================================================
def design(tr: pd.DataFrame, te: pd.DataFrame, feature_set: str, cfg: ProtocolConfig):
    """tr, te là các lát của load_frame(); tr phải sort theo ngày.

    Trả về Xtr, Xte, ytr, yte và meta (thống kê đã học, mask lọc giá)."""
    tr = tr.sort_values(["_d", "row"], kind="mergesort").copy()
    te = te.copy()
    assert tr["_d"].max() < te["_d"].min(), "Train phải đứng trước test theo ngày"
    meta = {}

    if cfg.price_filter == "train_quantile":
        lo, hi = tr["price"].quantile(list(cfg.price_q))
        keep = (tr["price"] >= lo) & (tr["price"] <= hi)
        meta.update(price_lo=float(lo), price_hi=float(hi),
                    train_dropped_by_price=int((~keep).sum()))
        tr = tr[keep]
        te["in_train_price_range"] = ((te["price"] >= lo) & (te["price"] <= hi)).astype(int)
    else:
        te["in_train_price_range"] = 1

    for name, sm in cfg.te_keys:
        tr["te_" + name], tr["cnt_" + name] = te_train_prior_days(tr[name], tr["y"].values, tr["_d"], sm)
        te["te_" + name], te["cnt_" + name] = te_test_batch(tr[name], tr["y"].values, te[name], sm)

    dmin = tr["_d"].min()
    for d in (tr, te):
        d["year"] = d["_d"].dt.year
        d["msin"] = np.sin(2 * np.pi * d["_d"].dt.month / 12)
        d["mcos"] = np.cos(2 * np.pi * d["_d"].dt.month / 12)
        d["days"] = (d["_d"] - dmin).dt.days

    cats = {}
    for enc_col, raw in CAT_COLS.items():
        cats[raw] = pd.Index(tr[raw].dropna().unique()).sort_values()
        for d in (tr, te):
            d[enc_col] = pd.Categorical(d[raw], categories=cats[raw]).codes  # -1 = thiếu/chưa gặp
    meta["categories"] = {k: len(v) for k, v in cats.items()}

    cols = FEATURE_SETS[feature_set]
    Atr = tr[cols].to_numpy(float)
    Ate = te[cols].to_numpy(float)
    med = np.nanmedian(Atr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for A in (Atr, Ate):
        r, c = np.where(~np.isfinite(A))
        A[r, c] = med[c]
    meta.update(columns=cols, impute_median=dict(zip(cols, np.round(med, 6).tolist())),
                n_train_used=int(len(tr)), train_rows=tr["row"].to_numpy(), test_rows=te["row"].to_numpy(),
                test_in_train_price_range=te["in_train_price_range"].to_numpy(),
                test_ptype=te["ptype"].to_numpy())
    return Atr, Ate, tr["y"].to_numpy(), te["y"].to_numpy(), meta


# =========================================================================
# 5. KIỂM TRA RÒ RỈ
# =========================================================================
def run_checks(f, splits, cfg, rng):
    out = {}
    for name, (a, b) in splits.items():
        tr, te = f.iloc[a], f.iloc[b]
        days_tr, days_te = set(tr["_d"]), set(te["_d"])
        res = dict(train_before_test=bool(tr["_d"].max() < te["_d"].min()),
                   no_shared_day=len(days_tr & days_te) == 0)
        for fs in FEATURE_SETS:
            Xa, Xb, _, _, _ = design(tr, te, fs, cfg)
            # (a) giá thật của test không ảnh hưởng gì
            te_p = te.copy()
            te_p["y"] = rng.permutation(te_p["y"].values)
            te_p["price"] = np.expm1(te_p["y"])
            Xa2, Xb2, _, _, _ = design(tr, te_p, fs, cfg)
            # (b) đặc trưng (không phải giá) của test không chạm vào thống kê train
            te_q = te.copy()
            for c in ["ptype", "lst_district", "lst_floorArea_med", "old_floorArea", "rnd_floorArea",
                      "project", "postal"]:
                te_q[c] = rng.permutation(te_q[c].values)
            Xa3, _, _, _, _ = design(tr, te_q, fs, cfg)
            res[fs] = dict(test_price_invariant=bool(np.array_equal(Xa, Xa2) and np.array_equal(Xb, Xb2)),
                           train_independent_of_test_features=bool(np.array_equal(Xa, Xa3)))
        out[name] = res

    # (c) TE của train chỉ dùng ngày trước hẳn: đổi y từ ngày t trở đi, mọi dòng có ngày <= t phải
    #     giữ nguyên TE. Chạy trên train của MỌI split (hold-out và cv1–cv5), ba mốc t mỗi split.
    pastonly = {}
    for sname, (a, _) in splits.items():
        tr = f.iloc[a].copy()
        days = np.sort(tr["_d"].unique())
        res = {}
        for t in days[[len(days) // 4, len(days) // 2, 3 * len(days) // 4]]:
            tr2 = tr.copy()
            m = tr2["_d"] >= t
            tr2.loc[m, "y"] = tr2.loc[m, "y"] + rng.normal(0, 1, m.sum())
            ok = True
            for name, sm in cfg.te_keys:
                e1, c1 = te_train_prior_days(tr[name], tr["y"].values, tr["_d"], sm)
                e2, c2 = te_train_prior_days(tr2[name], tr2["y"].values, tr2["_d"], sm)
                keep = (tr["_d"] <= t).to_numpy()
                ok &= np.array_equal(e1[keep], e2[keep], equal_nan=True)
                ok &= np.array_equal(c1[keep], c2[keep], equal_nan=True)
                # ngày sau t phải ĐỔI (nếu không, kiểm tra vô nghĩa)
                ok &= not np.array_equal(e1[~keep], e2[~keep], equal_nan=True)
            res[str(pd.Timestamp(t).date())] = bool(ok)
        pastonly[sname] = res
    out["train_te_uses_strictly_earlier_days"] = pastonly
    return out


def all_pass(x):
    if isinstance(x, dict):
        return all(all_pass(v) for v in x.values())
    return bool(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transactions", required=True, type=Path)
    ap.add_argument("--enriched", required=True, type=Path)
    ap.add_argument("--audit-dir", required=True, type=Path)
    ap.add_argument("--title-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = ProtocolConfig()
    rng = np.random.default_rng(SEED)

    f = load_frame(args.transactions, args.enriched, args.audit_dir, args.title_dir)
    splits = make_splits(f, cfg)
    split_manifest = {k: describe_split(f, a, b) for k, (a, b) in splits.items()}
    pd.DataFrame([dict(split=k, **v) for k, v in split_manifest.items()]).to_csv(
        args.out / "split_manifest.csv", index=False)

    # Thống kê đã học trên hold-out (để công bố ngưỡng lọc, số category)
    a, b = splits["holdout"]
    _, _, _, _, meta = design(f.iloc[a], f.iloc[b], "cea_struct_price", cfg)
    learned = {k: v for k, v in meta.items() if not isinstance(v, np.ndarray)}
    learned["test_in_train_price_range"] = int(meta["test_in_train_price_range"].sum())
    learned["test_ptype"] = pd.Series(meta["test_ptype"]).value_counts().to_dict()

    checks = run_checks(f, splits, cfg, rng)
    # (d) Kiểm tra end-to-end bước ghép, dựng lại từ dữ liệu thô (random_match_control.py).
    #     Các kiểm tra (a)(b) ở trên chạy SAU khi nạp bảng đặc trưng đã ghép, nên không phát hiện được
    #     rò rỉ nằm sẵn trong bước ghép; (d) bổ sung đúng chỗ đó.
    e2e = json.loads((args.title_dir.parent / "02b_random_pick_control" / "random_match_report.json")
                     .read_text(encoding="utf-8"))["end_to_end_checks"]
    checks["end_to_end_matching"] = dict(
        price_rule_detected_as_leaky=e2e["price_rule"]["share_pick_changed_permuted"] > 0.05,
        random_pick_invariant_to_price=e2e["random_pick"]["identical_when_price_permuted"],
        title_rule_invariant_to_price=(e2e["title_rule"]["identical_when_price_permuted"]
                                       and e2e["title_rule"]["identical_when_price_constant"]))
    checks["scope"] = ("(a)(b) chạy ở bước dựng ma trận cho mọi split và tập đặc trưng, trên bảng đặc trưng "
                       "đã ghép sẵn; (c) chạy trên train của mọi split, ba mốc ngày mỗi split; (d) dựng lại "
                       "bước ghép từ dữ liệu thô. Không kiểm tra độ trễ công bố dữ liệu CEA, không kiểm tra "
                       "thời điểm có sẵn của bảng tin đăng (không có ngày).")
    checks["ALL_PASS"] = all_pass({k: v for k, v in checks.items() if k != "scope"})
    with open(args.out / "checks.json", "w", encoding="utf-8") as fh:
        json.dump(checks, fh, ensure_ascii=False, indent=2)

    config = dict(protocol=asdict(cfg), feature_sets=FEATURE_SETS, splits=split_manifest,
                  holdout_learned_stats=learned, n_main=len(f),
                  note=("Hold-out bị khóa; chọn K/cấu hình/nhánh chỉ trên các fold cv*. "
                        "Báo cáo test cả trên toàn bộ và trên in_train_price_range."))
    with open(args.out / "protocol_config.json", "w", encoding="utf-8") as fh:
        json.dump(config, fh, ensure_ascii=False, indent=2, default=str)

    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        git=git_commit(script.parents[1]), seed=SEED,
        inputs=dict(transactions=dict(path=str(args.transactions), sha256=sha256(args.transactions)),
                    enriched=dict(path=str(args.enriched), sha256=sha256(args.enriched)),
                    title_features=dict(path=str(args.title_dir / "title_features_by_row.csv"),
                                        sha256=sha256(args.title_dir / "title_features_by_row.csv")),
                    audit_manifest=str(args.audit_dir / "manifest.json")),
        outputs=["split_manifest.csv", "protocol_config.json", "checks.json"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(pd.read_csv(args.out / "split_manifest.csv").to_string(index=False))
    print("\nlearned:", json.dumps({k: learned[k] for k in
                                    ("price_lo", "price_hi", "train_dropped_by_price",
                                     "test_in_train_price_range", "test_ptype")}, default=str))
    print("ALL_PASS:", checks["ALL_PASS"])
    if not checks["ALL_PASS"]:
        print(json.dumps(checks, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
