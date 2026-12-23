"""Chuyên đề 1 — Việc 2: làm giàu dữ liệu KHÔNG dùng giá thật, khóa = tên tòa.

Audit 27/10/2026 cho thấy `projectName` của rent_df.csv là từ khóa tìm kiếm lúc
thu thập, còn `title` mới là tên tòa của tin đăng. Script này ghép giao dịch
với tin đăng bằng `Project Name` (CEA) == `title` (listing) sau chuẩn hóa chữ,
rồi dùng đặc trưng TỔNG HỢP CẤP TÒA. Không đọc Transaction Price ở bất kỳ bước nào.

Quy tắc:
  - Tin đăng khử trùng theo `url` (một tin xuất hiện dưới nhiều từ khóa).
  - Khóa "NIL" và khóa rỗng không được ghép.
  - Khóa mơ hồ (cùng tên nhưng tin đăng thuộc > 1 district) không được ghép.
  - Dòng không ghép được giữ nguyên, đặc trưng để trống, cờ listing_matched = 0.

Nhóm đặc trưng:
  structural   — median floorArea, median bedrooms/bathrooms, district, region, tenure,
                 số tin đăng của tòa
  price_level  — median psf và median giá chào thuê của tòa (giá CHÀO của tin đăng
                 khác, không phải giá giao dịch). Tách riêng để ablation: bảng tin đăng
                 không có ngày, nên không chứng minh được tin có trước giao dịch.

Kiểm tra bất biến: dựng đặc trưng lại trên bản sao có Transaction Price bị
xáo trộn và bị thay bằng hằng số; kết quả phải giống hệt.

Chạy (.venv310):
  .venv310/bin/python chuyen_de1/title_enrichment.py \
      --transactions ../random-forest.OLD_BACKUP_20260709/src/storage/predict/transactions_rent_df.csv \
      --listings     ../random-forest.OLD_BACKUP_20260709/src/storage/data/rent_df.csv \
      --audit-dir results_chuyen_de1/01_data_audit \
      --out results_chuyen_de1/02_title_enrichment
"""
import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_audit import git_commit, parse_date, sha256  # noqa: E402

SEED = 42
BAD_KEYS = {"", "NIL", "NAN", "NA", "N A", "NONE", "-"}
STRUCTURAL = ["lst_n", "lst_floorArea_med", "lst_bedrooms_med", "lst_bathrooms_med",
              "lst_district", "lst_region", "lst_tenure"]
PRICE_LEVEL = ["lst_psf_med", "lst_price_med"]


def norm_key(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.upper()
            .str.replace(r"[^A-Z0-9 ]", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())


def mode_or_nan(s):
    m = s.dropna().mode()
    return m.iloc[0] if len(m) else np.nan


def building_table(ls: pd.DataFrame):
    u = ls.drop_duplicates("url").copy()
    u["key"] = norm_key(u["title"])
    u = u[~u["key"].isin(BAD_KEYS)]
    for c in ["floorArea", "bedrooms", "bathrooms", "psf", "price"]:
        u[c] = pd.to_numeric(u[c], errors="coerce")
    # bedrooms = -1 là giá trị đánh dấu, không phải số phòng
    u.loc[u["bedrooms"] < 0, "bedrooms"] = np.nan
    u.loc[u["floorArea"] <= 0, "floorArea"] = np.nan
    g = u.groupby("key")
    bt = pd.DataFrame({
        "lst_n": g.size(),
        "lst_floorArea_med": g["floorArea"].median(),
        "lst_bedrooms_med": g["bedrooms"].median(),
        "lst_bathrooms_med": g["bathrooms"].median(),
        "lst_district": g["district"].agg(mode_or_nan),
        "lst_region": g["region"].agg(mode_or_nan),
        "lst_tenure": g["tenure"].agg(mode_or_nan),
        "lst_psf_med": g["psf"].median(),
        "lst_price_med": g["price"].median(),
        "n_district": g["district"].nunique(),
    })
    ambiguous = bt.index[bt["n_district"] > 1]
    return bt.drop(index=ambiguous).drop(columns="n_district"), list(ambiguous), len(u)


def enrich(tx: pd.DataFrame, bt: pd.DataFrame) -> pd.DataFrame:
    """Chỉ dùng Project Name; không chạm vào Transaction Price."""
    key = norm_key(tx["Project Name"])
    out = bt.reindex(key.values)
    out.index = tx.index
    out.insert(0, "listing_matched", key.isin(bt.index).astype(int).values)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transactions", required=True, type=Path)
    ap.add_argument("--listings", required=True, type=Path)
    ap.add_argument("--audit-dir", required=True, type=Path,
                    help="Thư mục của data_audit.py, để lấy định nghĩa mẫu chính")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    audit_manifest = json.loads((args.audit_dir / "manifest.json").read_text(encoding="utf-8"))
    min_date = pd.Timestamp(audit_manifest["min_date"])
    rental_types = audit_manifest["rental_types"]

    tx = pd.read_csv(args.transactions, low_memory=False)
    ls = pd.read_csv(args.listings, low_memory=False)

    price = pd.to_numeric(tx["Transaction Price"], errors="coerce")
    d = tx["Transaction Date"].apply(parse_date)
    s_main = (price > 0) & d.notna() & (d >= min_date) & tx["Sale/Rental Type"].isin(rental_types)

    bt, ambiguous, n_listings_dedup = building_table(ls)
    feats = enrich(tx, bt)

    # ---- kiểm tra bất biến với giá thật ----
    rng = np.random.default_rng(SEED)
    tx_perm = tx.copy()
    tx_perm["Transaction Price"] = rng.permutation(tx["Transaction Price"].values)
    tx_const = tx.copy()
    tx_const["Transaction Price"] = 1.0
    invariance = {
        "permuted_price_identical": bool(enrich(tx_perm, bt).equals(feats)),
        "constant_price_identical": bool(enrich(tx_const, bt).equals(feats)),
    }

    # ---- độ phủ trên mẫu chính ----
    m = feats[s_main]
    pt = tx.loc[s_main, "Property Type"].fillna("<NA>")
    key = norm_key(tx.loc[s_main, "Project Name"])
    coverage = dict(
        main_n=int(s_main.sum()),
        matched=int(m["listing_matched"].sum()),
        share=round(float(m["listing_matched"].mean()), 4),
        by_property_type={k: dict(n=int(len(v)), matched=int(v.sum()), share=round(float(v.mean()), 4))
                          for k, v in m["listing_matched"].groupby(pt)},
        nil_or_bad_key_rows=int(key.isin(BAD_KEYS).sum()),
        ambiguous_key_rows=int(key.isin(set(ambiguous)).sum()),
        field_nonnull_among_matched={c: int(m.loc[m["listing_matched"] == 1, c].notna().sum())
                                     for c in STRUCTURAL + PRICE_LEVEL},
        listings_per_matched_building=(m.loc[m["listing_matched"] == 1, "lst_n"]
                                       .quantile([.1, .25, .5, .75, .9]).round(1).to_dict()),
    )
    # So với ghép cũ dùng giá thật (match_data.py): phủ theo dòng của mẫu chính
    report = dict(
        key_rule="norm(Project Name) == norm(title), tin đăng khử trùng theo url",
        listings_raw=len(ls), listings_dedup_valid_key=n_listings_dedup,
        buildings=int(len(bt)), ambiguous_keys_dropped=len(ambiguous),
        invariance=invariance, coverage_main_sample=coverage,
        feature_groups=dict(structural=STRUCTURAL, price_level=PRICE_LEVEL),
        limitation=("Bảng tin đăng không có ngày đăng/thu thập: không chứng minh được tin có trước "
                    "giao dịch; đặc trưng nhóm price_level phải ghi là hồi cứu và có ablation."),
    )
    with open(args.out / "title_enrichment_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=str)

    # Theo vị trí dòng trong file giao dịch (không xuất mã định danh)
    feats.insert(0, "row", np.arange(len(tx)))
    feats.insert(1, "in_main_sample", s_main.astype(int).values)
    feats.to_csv(args.out / "title_features_by_row.csv", index=False)
    bt.reset_index(names="building_key").to_csv(args.out / "building_features.csv", index=False)

    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        git=git_commit(script.parents[1]), seed=SEED,
        inputs={k: dict(path=str(p), sha256=sha256(p))
                for k, p in (("transactions", args.transactions), ("listings", args.listings))},
        main_sample=dict(from_audit=str(args.audit_dir), min_date=str(min_date.date()),
                         rental_types=rental_types),
        outputs=["title_enrichment_report.json", "title_features_by_row.csv", "building_features.csv"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(json.dumps({k: report[k] for k in ("buildings", "ambiguous_keys_dropped", "invariance")},
                     ensure_ascii=False))
    print(json.dumps(coverage, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
