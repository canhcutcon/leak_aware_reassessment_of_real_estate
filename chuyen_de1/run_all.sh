#!/usr/bin/env bash
# Chuyên đề 1 — chạy lại toàn bộ chuỗi thực nghiệm theo thứ tự (từ thư mục random-forest/).
#   bash chuyen_de1/run_all.sh [bước_bắt_đầu]
# Bước: 1 audit, 2 title, 3 random-pick, 4 protocol, 5 models, 6 paired, 7 segmentation, 8 assets
# Môi trường: .venv_cd1 (Python 3.12) vì .venv310 không import được SciPy trên macOS 27.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/Volumes/Zang_Vox/MAC_Zang_2026/GIANG/giang_workspace/chuyen_de_iuh/chuyen_de_1/thuc_nghiem_20261027/.venv_cd1/bin/python}"
B=../random-forest.OLD_BACKUP_20260709
TX=$B/src/storage/predict/transactions_rent_df.csv
EN=$B/rent_transactions_enriched.csv
LS=$B/src/storage/data/rent_df.csv
R=results_chuyen_de1
START="${1:-1}"
COMMON=(--transactions "$TX" --enriched "$EN" --audit-dir $R/01_data_audit --title-dir $R/02_title_enrichment)

step() { [ "$1" -ge "$START" ]; }
step 1 && $PY chuyen_de1/data_audit.py --transactions "$TX" --enriched "$EN" --listings "$LS" --out $R/01_data_audit
step 2 && $PY chuyen_de1/title_enrichment.py --transactions "$TX" --listings "$LS" --audit-dir $R/01_data_audit --out $R/02_title_enrichment
step 3 && $PY chuyen_de1/random_match_control.py --transactions "$TX" --enriched "$EN" --listings "$LS" --audit-dir $R/01_data_audit --out $R/02b_random_pick_control > /dev/null
step 4 && $PY chuyen_de1/protocol.py "${COMMON[@]}" --out $R/03_protocol
step 5 && $PY chuyen_de1/run_models.py "${COMMON[@]}" --protocol-dir $R/03_protocol --out $R/04_models > $R/04_models/run.log 2>&1
step 6 && $PY chuyen_de1/paired_compare.py "${COMMON[@]}" --models-dir $R/04_models --out $R/05_paired > $R/05_paired/run.log 2>&1
step 7 && $PY chuyen_de1/segmentation.py "${COMMON[@]}" --out $R/06_segmentation > $R/06_segmentation/run.log 2>&1
if step 8 && [ "${STOP:-8}" -ge 8 ]; then
  $PY chuyen_de1/make_report_assets.py --transactions "$TX" --enriched "$EN" --results $R --out $R/07_report_assets
  $PY chuyen_de1/make_report_assets.py --decimal en --transactions "$TX" --enriched "$EN" --results $R --out $R/07_report_assets_en
  $PY chuyen_de1/make_report_assets.py --font-size 11 --transactions "$TX" --enriched "$EN" --results $R --out $R/07_report_assets_slides
fi
echo "XONG từ bước $START"
