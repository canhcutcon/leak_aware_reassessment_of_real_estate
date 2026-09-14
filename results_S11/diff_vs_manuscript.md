# Chênh lệch: bộ số mới vs bản thảo hiện tại

Cột `Bản thảo` là giá trị **đang in** trong `main.tex`; cột `Pipeline` là giá trị tái sinh. Mọi dòng `CHENH` phải được sửa trong bản thảo.

## Data flow

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| Bản ghi có ngày | 53,241 | 53,239 | **CHENH -2.0000** |

## Leakage audit

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| corr(psf × floorArea, price) | 0.82 | 0.8608 | **CHENH +0.0408** |

## Bảng 4 — Cluster validation (Silhouette)

| K | Bản thảo | Pipeline | |
|---|---|---|---|
| 2 | 0.493 | 0.620 | **CHENH +0.1270** |
| 3 | 0.568 | 0.589 | **CHENH +0.0210** |
| 4 | 0.541 | 0.538 | OK |
| 5 | 0.526 | 0.537 | **CHENH +0.0110** |
| 6 | 0.531 | 0.537 | **CHENH +0.0060** |
| 7 | 0.531 | 0.531 | OK |

> **Silhouette đạt đỉnh ở K=2** trên tập canonical (bản thảo tuyên bố K=3).

## Bảng 5 — Cluster sizes

| Segment | Bản thảo | Pipeline (K-means) | |
|---|---|---|---|
| Segment 1 | -- | 10,231 |  |
| Segment 2 | -- | 51,152 |  |

## Bảng 5 hiện tại trong bản thảo = rule-based bands, không phải K-means

| Band | Bản thảo (gọi là K-means) | Pipeline (rule-based) | |
|---|---|---|---|
| < $3,000 | 17,724 | 17,739 | **CHENH +15.0000** |
| $3,000 – $6,000 | 33,049 | 33,049 | OK |
| > $6,000 | 10,573 | 10,595 | **CHENH +22.0000** |

> Các con số **tái lập chính xác** bằng ngưỡng thủ công → chúng đúng, chỉ bị gọi sai tên. Chuyển sang phụ lục với nhãn *rule-based rent bands*.

## Bảng — Model performance

| Model | Bản thảo | Pipeline | |
|---|---|---|---|
| Random Forest | 0.652 | 0.692 | **CHENH +0.0400** |
| XGBoost | 0.687 | 0.679 | **CHENH -0.0080** |
| LightGBM | 0.700 | 0.694 | **CHENH -0.0060** |
| CatBoost | 0.686 | 0.677 | **CHENH -0.0090** |
| Linear Regression | 0.562 | 0.565 | OK |

> **Mô hình mạnh nhất giờ là LightGBM** (bản thảo tuyên bố LightGBM).

## CV stability

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| Mean R² | 0.696 | 0.6945 | OK |
| SD | 0.022 | 0.0245 (ddof=1) | OK |

## Segmentation ΔR²

| Strategy | Bản thảo | Pipeline | CI ghép cặp | |
|---|---|---|---|---|
| 2 Clusters | -0.000 | +0.0021 | [+0.0000, +0.0041] | OK |
| 3 Clusters | -0.003 | +0.0014 | [-0.0005, +0.0032] | **CHENH +0.0044** |
| 4 Clusters | -0.005 | +0.0007 | [-0.0014, +0.0030] | **CHENH +0.0057** |
| 5 Clusters | -0.003 | -0.0054 | [-0.0082, -0.0025] | OK |

## Routing ablation

| Hạng mục | Bản thảo | Pipeline | |
|---|---|---|---|
| price-quantile (deployable) | -- | -0.0060 | MỚI |
| price-quantile (oracle) | -0.204 | -0.1687 | **CHENH +0.0353** |

## Protocols trên OBSERVED_AREA

| Protocol | Bản thảo | Pipeline | |
|---|---|---|---|
| Strict temporal hold-out (80/20) | 0.836 | 0.835 | OK |
| Random 5-fold CV | 0.850 | 0.847 | OK |
| Rolling-origin CV (expanding window) | 0.817 | 0.819 | OK |
