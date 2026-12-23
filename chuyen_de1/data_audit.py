"""Chuyên đề 1 — Việc 1: audit dữ liệu và luồng mẫu.

Chỉ đọc dữ liệu, không huấn luyện. Đầu ra (vào --out):
  data_audit.json        kiểm tra schema, giá, ngày, ID trùng, độ phủ ghép tin đăng
  data_flow.csv          luồng mẫu theo thứ tự xử lý tới MẪU CHÍNH
  feature_inventory.csv  nguồn và tính sẵn có của từng trường khi dự đoán
  manifest.json          hash đầu vào, hash script, git commit, phiên bản thư viện, lệnh chạy

Mẫu chính (chốt 27/10/2026, EXPERIMENT_PLAN_CHUYENDE1_20261027.md):
  giá dương + ngày giao dịch parse được + ngày >= --min-date
  + Sale/Rental Type thuộc --rental-types (mặc định chỉ "Whole Rental":
    New Sale là giá bán, Room Rental khác đơn vị — chỉ làm phân tích phụ).
Bộ lọc quantile giá KHÔNG thuộc định nghĩa mẫu: đó là tham số học từ train.

Không xuất giá trị của các cột định danh (Transaction No, Unit Number,
Registration Number, url) — chỉ xuất số đếm.

Chạy (môi trường .venv310):
  .venv310/bin/python chuyen_de1/data_audit.py \
      --transactions ../random-forest.OLD_BACKUP_20260709/src/storage/predict/transactions_rent_df.csv \
      --enriched     ../random-forest.OLD_BACKUP_20260709/rent_transactions_enriched.csv \
      --listings     ../random-forest.OLD_BACKUP_20260709/src/storage/data/rent_df.csv \
      --out results_chuyen_de1/01_data_audit
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = {"Transaction No", "Unit Number", "Registration Number", "url"}
LISTING_FIELDS = ["bedrooms", "bathrooms", "floorArea", "psf",
                  "district", "region", "intentType", "tenure"]

# Nguồn và tính sẵn có khi cần dự đoán giá của một giao dịch mới.
# available: yes / no / uncertain / id / target
INVENTORY = {
    "Transaction No":      ("CEA", "id", "Mã giao dịch; chỉ dùng khóa nội bộ"),
    "Block":               ("CEA", "yes", "Thuộc tính vị trí của căn"),
    "Floor":               ("CEA", "yes", "Thuộc tính của căn"),
    "Unit Number":         ("CEA", "id", "Định danh căn; không dùng làm đặc trưng"),
    "Postal Code":         ("CEA", "yes", "Vị trí"),
    "Property Type":       ("CEA", "yes", "Loại hình"),
    "Transaction Date":    ("CEA", "yes", "Mốc thời gian dự đoán; chỉ dùng thông tin trước ngày này"),
    "Represented":         ("CEA", "uncertain", "Bên đại lý đại diện; chỉ biết khi giao dịch đã có đại lý"),
    "Registration Number": ("CEA", "id", "Mã đăng ký đại lý; định danh"),
    "Sale/Rental Type":    ("CEA", "yes", "Thuê nguyên căn/phòng; quyết định đơn vị giá"),
    "Submission Date":     ("CEA", "no", "Ngày nộp hồ sơ sau giao dịch; không thay ngày giao dịch"),
    "Resubmission Date":   ("CEA", "no", "Ngày nộp lại sau giao dịch"),
    "Transaction Price":   ("CEA", "target", "Biến mục tiêu, SGD/tháng"),
    "Status":              ("CEA", "no", "Trạng thái hồ sơ, xác lập sau giao dịch"),
    "Project Name":        ("CEA", "yes", "Khóa dự án; khóa ghép tin đăng"),
}
for _f in LISTING_FIELDS:
    INVENTORY[_f] = ("listing qua match_data.py (chọn ứng viên theo |psf*floorArea - giá thật|)",
                     "no" if _f == "psf" else "uncertain",
                     "psf*floorArea tái dựng giá thật" if _f == "psf"
                     else "Phụ thuộc giá thật nếu giá trị đổi giữa các ứng viên cùng dự án; "
                          "xem listing_field_variation trong data_audit.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(cwd):
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=cwd, capture_output=True,
                               text=True, check=True).stdout.strip() != ""
        return {"commit": rev, "dirty": dirty}
    except Exception as e:  # noqa: BLE001
        return {"commit": None, "error": str(e)}


def parse_date(x):
    """Bản sao đúng của sncs_pipeline.parse_date (dòng 119–128) để audit dùng cùng quy tắc."""
    if pd.isna(x):
        return pd.NaT
    s = str(x).strip()
    for f in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%b-%y", "%Y/%m/%d"):
        try:
            return pd.Timestamp(datetime.strptime(s, f))
        except Exception:
            pass
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def schema(df):
    out = []
    for c in df.columns:
        s = df[c]
        row = dict(column=c, dtype=str(s.dtype), n_nonnull=int(s.notna().sum()),
                   n_missing=int(s.isna().sum()), n_unique=int(s.nunique(dropna=True)))
        out.append(row)
    return out


def quantiles(s):
    s = s.dropna()
    if s.empty:
        return {}
    q = s.quantile([0, .005, .01, .05, .25, .5, .75, .95, .99, .995, 1])
    return {f"q{k:g}": round(float(v), 4) for k, v in q.items()}


def audit_transactions(tx, min_date):
    a = {}
    a["n_rows"] = len(tx)
    a["n_cols"] = tx.shape[1]
    a["schema"] = schema(tx)

    tn = tx["Transaction No"]
    a["ids"] = dict(
        transaction_no_missing=int(tn.isna().sum()),
        transaction_no_duplicated_rows=int(tn.duplicated(keep=False).sum()),
        transaction_no_duplicate_groups=int(tn[tn.duplicated(keep=False)].nunique()),
        exact_duplicate_rows=int(tx.duplicated(keep="first").sum()),
    )

    price = pd.to_numeric(tx["Transaction Price"], errors="coerce")
    a["price_sgd_month"] = dict(
        missing=int(tx["Transaction Price"].isna().sum()),
        non_numeric=int((price.isna() & tx["Transaction Price"].notna()).sum()),
        le_zero=int((price <= 0).sum()),
        quantiles_positive=quantiles(price[price > 0]),
        # Ngưỡng heuristic chỉ để nhìn đơn vị, KHÔNG dùng làm bộ lọc.
        lt_100=int(((price > 0) & (price < 100)).sum()),
        gt_50000=int((price > 50000).sum()),
    )
    by_type = (pd.DataFrame({"t": tx["Sale/Rental Type"].fillna("<NA>"), "p": price})
               .groupby("t")["p"].agg(["count", "median"]))
    a["price_by_rental_type"] = {k: dict(n=int(v["count"]), median=float(v["median"]))
                                 for k, v in by_type.iterrows()}

    d = tx["Transaction Date"].apply(parse_date)
    sub = tx["Submission Date"].apply(parse_date)
    a["transaction_date"] = dict(
        missing=int(tx["Transaction Date"].isna().sum()),
        unparseable=int((d.isna() & tx["Transaction Date"].notna()).sum()),
        parsed=int(d.notna().sum()),
        min_parsed=str(d.min().date()) if d.notna().any() else None,
        max_parsed=str(d.max().date()) if d.notna().any() else None,
        before_min_date=int((d < min_date).sum()),
        after_audit_day=int((d > pd.Timestamp.today().normalize()).sum()),
        years=({str(int(k)): int(v) for k, v in d.dt.year.value_counts().sort_index().items()}),
        distinct_days=int(d.dt.normalize().nunique()),
        has_time_of_day=bool((d.dropna() != d.dropna().dt.normalize()).any()),
    )
    both = d.notna() & sub.notna()
    a["submission_vs_transaction"] = dict(
        both_parsed=int(both.sum()),
        submission_before_transaction=int((sub[both] < d[both]).sum()),
        lag_days_quantiles=quantiles((sub[both] - d[both]).dt.days.astype(float)),
    )
    a["categorical_counts"] = {c: {str(k): int(v) for k, v in
                                   tx[c].fillna("<NA>").value_counts().items()}
                               for c in ["Property Type", "Sale/Rental Type", "Status", "Represented"]}
    return a, price, d


def audit_enriched(tx, en):
    a = {"n_rows": len(en), "n_cols": en.shape[1], "schema": schema(en)}
    a["same_row_count"] = len(en) == len(tx)
    if len(en) == len(tx):
        a["transaction_no_aligned"] = bool(
            (en["Transaction No"].astype(str).values == tx["Transaction No"].astype(str).values).all())
        # match_data.py chuẩn hóa Project Name (strip + upper) trước khi ghi
        mism = {}
        for c in tx.columns:
            l, r = tx[c], en[c]
            if c == "Project Name":
                l = l.str.strip().str.upper()
            eq = (l.astype(str) == r.astype(str)) | (l.isna() & r.isna())
            if (~eq).sum():
                mism[c] = int((~eq).sum())
        a["transaction_columns_mismatch"] = mism
    lf = en[LISTING_FIELDS]
    matched = lf.notna().any(axis=1)
    a["listing_matched"] = dict(n=int(matched.sum()), share=round(float(matched.mean()), 4),
                                all_fields_present=int(lf.notna().all(axis=1).sum()))
    a["listing_field_missing"] = {c: int(en[c].isna().sum()) for c in LISTING_FIELDS}
    a["sentinels"] = dict(
        bedrooms_eq_minus1=int((pd.to_numeric(en["bedrooms"], errors="coerce") == -1).sum()),
        floorArea_le_0=int((pd.to_numeric(en["floorArea"], errors="coerce") <= 0).sum()),
    )
    a["floorArea_quantiles"] = quantiles(pd.to_numeric(en["floorArea"], errors="coerce"))
    return a, matched


def audit_listings(ls, tx):
    a = {"n_rows": len(ls), "n_cols": ls.shape[1], "schema": schema(ls)}
    a["has_listing_date_column"] = any(k in c.lower() for c in ls.columns
                                       for k in ("date", "time", "posted", "created", "scraped"))
    a["has_postalCode_column"] = "postalCode" in ls.columns
    a["has_floor_column"] = "floor" in ls.columns
    a["url_duplicated_rows"] = int(ls["url"].duplicated(keep=False).sum()) if "url" in ls else None
    a["exact_duplicate_rows"] = int(ls.duplicated().sum())

    proj = ls["projectName"].str.strip().str.upper()
    tproj = tx["Project Name"].str.strip().str.upper()
    cand = proj.value_counts()
    ncand = tproj.map(cand).fillna(0).astype(int)
    a["candidates_per_transaction"] = dict(
        zero=int((ncand == 0).sum()), one=int((ncand == 1).sum()),
        ge2=int((ncand >= 2).sum()), quantiles=quantiles(ncand.astype(float)))

    # Với mỗi trường: trong các dự án có >= 2 tin đăng, tỷ lệ dự án có giá trị
    # thay đổi giữa các ứng viên. Nếu thay đổi, việc chọn theo giá quyết định giá trị.
    multi = cand[cand >= 2].index
    sub = ls.assign(_p=proj)[proj.isin(multi)]
    var = {}
    for c in LISTING_FIELDS:
        nun = sub.groupby("_p")[c].nunique(dropna=False)
        varying = nun[nun > 1].index
        var[c] = dict(projects_multi=int(len(nun)),
                      projects_varying=int(len(varying)),
                      share_projects_varying=round(float(len(varying) / max(len(nun), 1)), 4),
                      transactions_in_varying_projects=int(tproj.isin(varying).sum()))
    a["listing_field_variation"] = var
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transactions", required=True, type=Path)
    ap.add_argument("--enriched", required=True, type=Path)
    ap.add_argument("--listings", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-date", default="2018-01-01")
    ap.add_argument("--rental-types", default="Whole Rental",
                    help="Các Sale/Rental Type thuộc mẫu chính, phân tách bằng dấu phẩy")
    args = ap.parse_args()
    min_date = pd.Timestamp(args.min_date)
    args.out.mkdir(parents=True, exist_ok=True)

    tx = pd.read_csv(args.transactions, low_memory=False)
    en = pd.read_csv(args.enriched, low_memory=False)
    ls = pd.read_csv(args.listings, low_memory=False)

    tx_a, price, d = audit_transactions(tx, min_date)
    en_a, matched = audit_enriched(tx, en)
    ls_a = audit_listings(ls, tx)

    # ---- luồng mẫu theo thứ tự xử lý ----
    s_price = price.notna() & (price > 0)
    s_date = s_price & d.notna()
    s_valid = s_date & (d >= min_date)
    rental_types = [t.strip() for t in args.rental_types.split(",") if t.strip()]
    s_main = s_valid & tx["Sale/Rental Type"].isin(rental_types)
    rows = [
        ("0_raw", "Toàn bộ dòng giao dịch CEA", len(tx)),
        ("1_price_positive", "Giá parse được và > 0", int(s_price.sum())),
        ("2_date_parsed", "và ngày giao dịch parse được", int(s_date.sum())),
        ("3_dated_valid", f"và ngày >= {min_date.date()}", int(s_valid.sum())),
        ("4_main_sample", f"và Sale/Rental Type ∈ {rental_types} — MẪU CHÍNH", int(s_main.sum())),
    ]
    flow = pd.DataFrame(rows, columns=["step", "rule", "n"])
    flow["dropped"] = (-flow["n"].diff()).fillna(0).astype("Int64")
    side_types = [(f"S_excluded_type_{t.replace(' ', '_')}",
                   f"Phụ: bị loại ở bước 4 — Sale/Rental Type = {t}",
                   int((s_valid & (tx["Sale/Rental Type"].fillna("<NA>") == t)).sum()), pd.NA)
                  for t in tx.loc[s_valid & ~s_main, "Sale/Rental Type"].fillna("<NA>").unique()]
    side = pd.DataFrame(side_types + [
        ("S_main_listing_matched", "Phụ: mẫu chính có ghép được tin đăng (nhánh làm giàu)",
         int((s_main & matched.values).sum()), pd.NA),
        ("S_main_listing_unmatched", "Phụ: mẫu chính không ghép được — giữ lại, cờ listing_matched=0",
         int((s_main & ~matched.values).sum()), pd.NA),
        ("S_main_area_observed", "Phụ: mẫu chính có floorArea > 0 từ tin đăng (≈ tập 'matched' cũ)",
         int((s_main & (pd.to_numeric(en["floorArea"], errors="coerce") > 0).values).sum()), pd.NA),
    ], columns=["step", "rule", "n", "dropped"]).astype({"dropped": "Int64"})
    flow = pd.concat([flow, side], ignore_index=True)
    flow.to_csv(args.out / "data_flow.csv", index=False)

    dm = d[s_main]
    main_info = dict(
        definition=(f"Transaction Price > 0, Transaction Date parse được, ngày >= {min_date.date()}, "
                    f"Sale/Rental Type ∈ {rental_types}"),
        rental_types=rental_types,
        n=int(s_main.sum()), date_min=str(dm.min().date()), date_max=str(dm.max().date()),
        distinct_days=int(dm.dt.normalize().nunique()),
        listing_matched=int((s_main & matched.values).sum()),
        price_quantiles=quantiles(price[s_main]),
        by_rental_type={str(k): dict(n=int(v["count"]), median=float(v["median"]))
                        for k, v in pd.DataFrame({"t": tx.loc[s_main, "Sale/Rental Type"].fillna("<NA>"),
                                                  "p": price[s_main]}).groupby("t")["p"]
                        .agg(["count", "median"]).iterrows()},
        by_status={str(k): int(v) for k, v in
                   tx.loc[s_main, "Status"].fillna("<NA>").value_counts().items()},
        exact_duplicate_rows=int(tx[s_main].duplicated(keep="first").sum()),
        transaction_no_duplicated_rows=int(tx.loc[s_main, "Transaction No"].duplicated(keep=False).sum()),
        note="Bộ lọc quantile giá không thuộc định nghĩa mẫu; nếu dùng phải học từ train.",
    )

    inv = pd.DataFrame([dict(column=c, source=v[0], available_at_prediction=v[1], note=v[2])
                        for c, v in INVENTORY.items()])
    inv["in_file"] = inv["column"].map(lambda c: ",".join(
        n for n, df in (("transactions", tx), ("enriched", en)) if c in df.columns))
    inv.to_csv(args.out / "feature_inventory.csv", index=False)

    audit = dict(main_sample=main_info, transactions=tx_a, enriched=en_a, listings=ls_a)
    with open(args.out / "data_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2, default=str)

    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), executable=sys.executable,
        pandas=pd.__version__, numpy=np.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        git=git_commit(script.parents[1]),
        inputs={k: dict(path=str(p), sha256=sha256(p), rows=n)
                for k, p, n in (("transactions", args.transactions, len(tx)),
                                ("enriched", args.enriched, len(en)),
                                ("listings", args.listings, len(ls)))},
        min_date=str(min_date.date()),
        rental_types=rental_types,
        outputs=["data_audit.json", "data_flow.csv", "feature_inventory.csv"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(flow.to_string(index=False))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
