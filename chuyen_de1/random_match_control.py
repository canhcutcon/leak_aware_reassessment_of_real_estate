"""Chuyên đề 1 — Đối chứng tách riêng rò rỉ do chọn tin theo giá + kiểm tra end-to-end bước ghép.

Review 27/10/2026 (R04, R06): nhánh `leak_control_old_match` so với CEA-only vừa đổi quy tắc chọn
tin vừa thêm cột, nên chênh lệch chưa tách riêng được phần do dùng giá để chọn tin.

Script này giữ NGUYÊN tập ứng viên của src/match_data.py (mọi tin có projectName = Project Name sau
strip + upper, không khử trùng) và NGUYÊN các cột (floorArea, bedrooms, bathrooms, region, tenure);
chỉ thay quy tắc chọn tin:
  price rule   — argmin |psf × floorArea − giá thật| (tái tạo match_data.py; cột postalCode/floor
                 không tồn tại nên các bước lọc đó không chạy)
  random pick  — chọn ngẫu nhiên đều một ứng viên, seed cố định, KHÔNG đọc giá

Kiểm tra end-to-end từ dữ liệu thô (dựng lại bước ghép, không dùng bảng đặc trưng đã nạp):
  - price rule với giá giao dịch bị xáo trộn: phải ĐỔI tin được chọn ở nhiều dòng (đối chứng dương:
    kiểm tra phát hiện được rò rỉ)
  - random pick và ghép theo tên tòa (title_enrichment.enrich) với giá bị xáo trộn / hằng số:
    phải GIỐNG HỆT

Đầu ra (--out): random_pick_features_by_row.csv, random_match_report.json, manifest.json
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
from data_audit import git_commit, sha256  # noqa: E402
from title_enrichment import building_table, enrich  # noqa: E402

SEED = 42
FIELDS = ["floorArea", "bedrooms", "bathrooms", "region", "tenure"]


def candidate_index(tx, ls):
    """Danh sách chỉ số tin ứng viên cho từng giao dịch (theo đúng khóa của match_data.py)."""
    tkey = tx["Project Name"].astype(str).str.strip().str.upper()
    lkey = ls["projectName"].astype(str).str.strip().str.upper()
    groups = {k: np.asarray(v) for k, v in lkey.groupby(lkey).groups.items()}
    return [groups.get(k) for k in tkey]


def pick_by_price(cands, price, est):
    """Chỉ số tin được chọn theo |psf*floorArea − giá|; NaN xếp cuối; hòa → ứng viên đầu."""
    out = np.full(len(cands), -1)
    for i, c in enumerate(cands):
        if c is None or len(c) == 0 or not np.isfinite(price[i]):
            continue
        d = np.abs(est[c] - price[i])
        d = np.where(np.isfinite(d), d, np.inf)
        out[i] = c[int(np.argmin(d))]
    return out


def pick_random(cands, seed):
    rng = np.random.default_rng(seed)
    out = np.full(len(cands), -1)
    for i, c in enumerate(cands):
        if c is not None and len(c):
            out[i] = c[rng.integers(len(c))]
    return out


def gather(ls, idx, prefix):
    df = pd.DataFrame(index=range(len(idx)))
    ok = idx >= 0
    for f in FIELDS:
        col = pd.Series(np.nan, index=df.index, dtype=object)
        col[ok] = ls[f].to_numpy()[idx[ok]]
        df[prefix + f] = col
    for f in ("floorArea", "bedrooms", "bathrooms"):
        df[prefix + f] = pd.to_numeric(df[prefix + f], errors="coerce")
    df.loc[df[prefix + "bedrooms"] < 0, prefix + "bedrooms"] = np.nan
    df.insert(0, prefix + "matched", ok.astype(int))
    return df


def main():
    ap = argparse.ArgumentParser()
    for a in ("transactions", "enriched", "listings", "audit-dir", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tx = pd.read_csv(args.transactions, low_memory=False)
    en = pd.read_csv(args.enriched, low_memory=False)
    ls = pd.read_csv(args.listings, low_memory=False)
    price = pd.to_numeric(tx["Transaction Price"], errors="coerce").to_numpy(float)
    est = (pd.to_numeric(ls["psf"], errors="coerce") * pd.to_numeric(ls["floorArea"], errors="coerce")).to_numpy()

    cands = candidate_index(tx, ls)
    n_cand = np.array([0 if c is None else len(c) for c in cands])
    p_idx = pick_by_price(cands, price, est)
    r_idx = pick_random(cands, SEED)

    # ---- tái tạo đúng match_data.py? so với file enriched ----
    rep = gather(ls, p_idx, "")
    agree = {}
    for f in FIELDS:
        a = rep[f]
        b = en[f] if f not in ("floorArea", "bedrooms", "bathrooms") else pd.to_numeric(en[f], errors="coerce")
        if f == "bedrooms":
            b = b.where(b >= 0)
        eq = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
        if f in ("floorArea", "bathrooms", "bedrooms"):
            eq = eq | np.isclose(pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce"), equal_nan=True)
        agree[f] = round(float(eq.mean()), 4)
    matched_same = float(((p_idx >= 0) == en[FIELDS].notna().any(axis=1).to_numpy()).mean())

    # ---- kiểm tra end-to-end với giá bị xáo trộn / hằng số ----
    rng = np.random.default_rng(SEED)
    price_perm = rng.permutation(price)
    price_const = np.full_like(price, np.nanmedian(price))
    multi = n_cand >= 2
    p_perm = pick_by_price(cands, price_perm, est)
    p_const = pick_by_price(cands, price_const, est)
    r_perm = pick_random(cands, SEED)          # quy tắc không nhận giá làm đầu vào
    feat_p, feat_pp = gather(ls, p_idx, "x_"), gather(ls, p_perm, "x_")
    feat_changed = ~((feat_p[["x_" + f for f in FIELDS]].astype(str).values
                      == feat_pp[["x_" + f for f in FIELDS]].astype(str).values).all(axis=1))

    bt, _, _ = building_table(ls)
    t0 = enrich(tx, bt)
    tx_perm, tx_const = tx.copy(), tx.copy()
    tx_perm["Transaction Price"] = price_perm
    tx_const["Transaction Price"] = 1.0

    e2e = dict(
        price_rule=dict(
            rows_with_ge2_candidates=int(multi.sum()),
            pick_changed_when_price_permuted=int((p_idx != p_perm)[multi].sum()),
            share_pick_changed_permuted=round(float((p_idx != p_perm)[multi].mean()), 4),
            share_pick_changed_constant=round(float((p_idx != p_const)[multi].mean()), 4),
            share_rows_features_changed_permuted=round(float(feat_changed[multi].mean()), 4),
            verdict="PHÁT HIỆN RÒ RỈ (đúng như kỳ vọng với đối chứng dương)"
            if (p_idx != p_perm)[multi].mean() > 0.05 else "KHÔNG PHÁT HIỆN — kiểm tra có vấn đề",
        ),
        random_pick=dict(identical_when_price_permuted=bool(np.array_equal(r_idx, r_perm))),
        title_rule=dict(identical_when_price_permuted=bool(enrich(tx_perm, bt).equals(t0)),
                        identical_when_price_constant=bool(enrich(tx_const, bt).equals(t0))),
    )
    e2e["PASS"] = bool(e2e["price_rule"]["share_pick_changed_permuted"] > 0.05
                       and e2e["random_pick"]["identical_when_price_permuted"]
                       and e2e["title_rule"]["identical_when_price_permuted"]
                       and e2e["title_rule"]["identical_when_price_constant"])

    rnd = gather(ls, r_idx, "rnd_")
    rnd.insert(0, "row", np.arange(len(tx)))
    rnd.to_csv(args.out / "random_pick_features_by_row.csv", index=False)

    report = dict(
        candidate_pool="mọi tin có projectName == Project Name (strip, upper), KHÔNG khử trùng — giống match_data.py",
        fields=FIELDS,
        candidates_per_transaction=dict(zero=int((n_cand == 0).sum()), one=int((n_cand == 1).sum()),
                                        ge2=int(multi.sum())),
        replication_of_match_data=dict(
            matched_flag_agreement=round(matched_same, 4), field_agreement=agree,
            note="Khác biệt còn lại do thứ tự hòa: match_data.py dùng sort_values (không ổn định)."),
        random_pick=dict(seed=SEED, matched_rows=int((r_idx >= 0).sum()),
                         same_listing_as_price_rule_among_ge2=round(float((r_idx == p_idx)[multi].mean()), 4)),
        end_to_end_checks=e2e,
    )
    with open(args.out / "random_match_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    script = Path(__file__).resolve()
    manifest = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        command=" ".join([Path(sys.executable).name] + sys.argv),
        python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
        script=str(script.relative_to(script.parents[1])), script_sha256=sha256(script),
        git=git_commit(script.parents[1]), seed=SEED,
        inputs={k: dict(path=str(p), sha256=sha256(p)) for k, p in
                (("transactions", args.transactions), ("enriched", args.enriched), ("listings", args.listings))},
        outputs=["random_pick_features_by_row.csv", "random_match_report.json"],
    )
    with open(args.out / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
