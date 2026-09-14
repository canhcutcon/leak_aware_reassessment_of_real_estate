# Chênh lệch: bộ số mới vs bản thảo hiện tại

Cột `Bản thảo` là giá trị **đang in** trong `main.tex`; cột `Pipeline` là giá trị tái sinh. Mọi dòng `CHENH` phải được sửa trong bản thảo.

## Data flow

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| Bản ghi có ngày | 53,241 | 53,239 | **CHENH -2.0000** |

## Leakage audit

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| corr(psf × floorArea, price) | 0.82 | 0.8606 | **CHENH +0.0406** |

## Bảng 4 — Cluster validation (Silhouette)

| K | Bản thảo | Pipeline | |
|---|---|---|---|
| 2 | 0.493 | 0.622 | **CHENH +0.1290** |
| 3 | 0.568 | 0.595 | **CHENH +0.0270** |
| 4 | 0.541 | 0.541 | OK |
| 5 | 0.526 | 0.538 | **CHENH +0.0120** |
| 6 | 0.531 | 0.537 | **CHENH +0.0060** |
| 7 | 0.531 | 0.523 | **CHENH -0.0080** |

> **Silhouette đạt đỉnh ở K=2** trên tập canonical (bản thảo tuyên bố K=3).

## Bảng 5 — Cluster sizes

| Segment | Bản thảo | Pipeline (K-means) | |
|---|---|---|---|
| Segment 1 | -- | 10,216 |  |
| Segment 2 | -- | 51,130 |  |

## Bảng 5 hiện tại trong bản thảo = rule-based bands, không phải K-means

| Band | Bản thảo (gọi là K-means) | Pipeline (rule-based) | |
|---|---|---|---|
| < $3,000 | 17,724 | 17,724 | OK |
| $3,000 – $6,000 | 33,049 | 33,049 | OK |
| > $6,000 | 10,573 | 10,573 | OK |

> Các con số **tái lập chính xác** bằng ngưỡng thủ công → chúng đúng, chỉ bị gọi sai tên. Chuyển sang phụ lục với nhãn *rule-based rent bands*.

## Bảng — Model performance

| Model | Bản thảo | Pipeline | |
|---|---|---|---|
| Random Forest | 0.652 | 0.697 | **CHENH +0.0450** |
| XGBoost | 0.687 | 0.672 | **CHENH -0.0150** |
| LightGBM | 0.700 | 0.693 | **CHENH -0.0070** |
| CatBoost | 0.686 | 0.680 | **CHENH -0.0060** |
| Linear Regression | 0.562 | 0.568 | **CHENH +0.0060** |

> **Mô hình mạnh nhất giờ là Random Forest** (bản thảo tuyên bố LightGBM).

## CV stability

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| Mean R² | 0.696 | 0.6958 | OK |
| SD | 0.022 | 0.0240 (ddof=1) | OK |

## Segmentation ΔR²

| Strategy | Bản thảo | Pipeline | CI ghép cặp | |
|---|---|---|---|---|
| 2 Clusters | -0.000 | +0.0011 | [-0.0007, +0.0030] | OK |
| 3 Clusters | -0.003 | -0.0017 | [-0.0041, +0.0006] | OK |
| 4 Clusters | -0.005 | -0.0069 | [-0.0096, -0.0041] | OK |
| 5 Clusters | -0.003 | -0.0055 | [-0.0078, -0.0032] | OK |

## Routing ablation

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| price-quantile (deployable) | -- | -0.0060 | MỚI |
| price-quantile (oracle) | -0.204 | -0.1522 | **CHENH +0.0518** |

## Protocols trên OBSERVED_AREA

| Protocol | Bản thảo | Pipeline | |
|---|---|---|---|
| Strict temporal hold-out (80/20) | 0.836 | 0.836 | OK |
| Random 5-fold CV | 0.850 | 0.847 | OK |
| Rolling-origin CV (expanding window) | 0.817 | 0.819 | OK |
