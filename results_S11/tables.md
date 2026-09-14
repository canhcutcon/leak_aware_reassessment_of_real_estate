# Bảng tái sinh — SNCS-D-26-00878
_Sinh từ `manifest.json` bởi `make_tables.py`. Môi trường khoá: python 3.10.21 · sklearn 1.7.2 · lightgbm 4.7.0 · xgboost 3.2.0 · catboost 1.2.10 · seed 42._

**Mọi con số dưới đây đến từ MỘT lần chạy của MỘT script trong MỘT môi trường.**

## Data flow

| Bước | Số bản ghi |
|---|---|
| Canonical file | 61,984 |
| Giá dương hợp lệ | 61,946 |
| Trong [0.5%, 99.5%] giá ($470–$42,000) | 61,383 |
| Có ngày giao dịch dùng được | 53,239 (85.9%) |
| Ngày bất hợp lý (<2018) → NaT | 2 |
| Có floorArea quan sát thật | 45,721 (74.5%) |

**Ba population dùng xuyên suốt bài:**

| Tên | N | Định nghĩa |
|---|---|---|
| CANONICAL | 61,383 | sau lọc giá |
| FULL_DATED | 52,750 | CANONICAL ∩ có ngày; floorArea **impute** |
| OBSERVED_AREA | 41,330 | FULL_DATED ∩ floorArea quan sát thật (= tập listing-matched) |
| UNOBSERVED_AREA | 11,420 | phần bù |

## Bảng 1 — Dataset statistics

| Đặc điểm | Giá trị | % |
|---|---|---|
| Tổng giao dịch | 61,984 | 100.0% |
| Khoảng ngày giao dịch | 2019-01-10 — 2025-06-13 | |
| Quận quy hoạch | 29 | |
| Condominium/Apartments | 41,383 | 66.8% |
| HDB | 17,188 | 27.7% |
| Landed | 2,551 | 4.1% |
| Other | 672 | 1.1% |
| Executive Condominium | 130 | 0.2% |
| Strata-Landed | 60 | 0.1% |
| Giá — mean | $4,393 | |
| Giá — median | $3,700 | |
| Giá — SD (ddof=1) | $3,194 | |
| Giá — range | $470 – $42,000 | |

*Provenance — population: property type trên toàn 61,984; giá trên 61,383 sau lọc · prediction-time information: n/a (mô tả) · split: n/a · model: n/a · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng mới — Leakage audit (Algorithm 1 + Step 2b)

τ = 0.8. Cặp pre-registered theo đơn vị đo: floorArea psf *

| Feature | \|r\| biên | Cơ chế rò rỉ | Quy tắc phát hiện | Loại bỏ |
|---|---|---|---|---|
| `psf` | 0.169 | reconstructs target via floorArea * psf (r=+0.86) | Step 2b (algebraic composition) | có |
| `proj_avg_incl` | 0.609 | group statistic contains the row's own target | Step 3 (aggregation incl. current obs) | có |
| `mth_med_incl` | 0.098 | group statistic contains the row's own target | Step 3 (aggregation incl. current obs) | có |
| `price_pct_in_mth` | 0.832 | marginal correlation with target; name matches derived-feature keyword; group statistic contains the row's own target | Step 1 (corr); Step 2 (keyword); Step 3 (aggregation incl. current obs) | có |

**Step 2b — algebraic composition (đánh giá trên hàng cả hai thành phần quan sát thật):**

| Cặp | n cả hai quan sát | corr trên hàng quan sát | corr nếu impute trước | Cờ |
|---|---|---|---|---|
| `floorArea * psf` | 45,634 | **+0.8608** | +0.6797 | CỜ |

> Median-imputation làm loãng quan hệ đại số và **che leak khỏi correlation screen**. Kiểm tra đại số phải chạy trên hàng quan sát thật.

## Bảng 4 — Cluster validation

| K | Silhouette | Davies-Bouldin | Calinski-Harabasz | WCSS |
|---|---|---|---|---|
| **2** | **0.620** | 0.521 | 79,686 | 11,672 |
| 3 | 0.589 | 0.511 | 138,228 | 4,874 |
| 4 | 0.538 | 0.527 | 162,972 | 3,015 |
| 5 | 0.537 | 0.533 | 186,308 | 2,041 |
| 6 | 0.537 | 0.517 | 209,305 | 1,486 |
| 7 | 0.531 | 0.525 | 229,940 | 1,143 |

*Provenance — population: CANONICAL (N=61,383) · prediction-time information: log-price only · split: n/a · model: K-means, n_init=10 · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng 5 — Cluster characteristics (nhãn K-means thật tại K=2)

> Nguồn: K-means labels at silhouette-maximising K=2. Đây là kết quả phân cụm, tách bạch với bảng *rule-based rent bands* bên dưới.

| Đặc điểm | Segment 1 | Segment 2 |
|---|---|---|
| Cluster size | 10,231 (16.7%) | 51,152 (83.3%) |
| Price range (SGD) | 470–2,288 | 2,300–42,000 |
| Mean price (SGD) | 1,277 | 5,016 |
| Avg. floor area (sqft) | 529.5 (n=10,231) | 928.6 (n=51,152) |
| Avg. bedrooms | 0.83 (n=10,231) | 1.97 (n=51,152) |

Biên giá do K-means sinh ra: [470, 2,288] · [2,300, 42,000]

*Provenance — population: CANONICAL (N=61,383) · prediction-time information: log-price only · split: n/a · model: K-means K=2 · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Phụ lục — Rule-based rent bands (ngưỡng thủ công, KHÔNG phải K-means)

> MANUAL price thresholds — descriptive only, NOT a clustering result

| Band | n | % | Mean price | Avg. floor area (sqft) | Avg. bedrooms |
|---|---|---|---|---|---|
| < $3,000 | 17,739 | 28.9% | $1,857 | 546.0 (n=17,739) | 0.96 (n=17,739) |
| $3,000 – $6,000 | 33,049 | 53.8% | $4,117 | 807.6 (n=33,049) | 1.87 (n=33,049) |
| > $6,000 | 10,595 | 17.3% | $9,500 | 1,561.5 (n=10,595) | 2.87 (n=10,595) |

Mức trùng khớp với K-means K=3: **76.3%** — hai cách phân đoạn KHÁC nhau; không được trình bày lẫn lộn.

## Hai mô hình dẫn đầu — có phân biệt được không?

| Mô hình | R² |
|---|---|
| Random Forest | 0.8351 |
| LightGBM | 0.8337 |

ΔR² = **+0.0014**, 95% CI ghép cặp **[-0.0024, +0.0050]** → **không phân biệt được**. Random Forest được chọn làm mô hình trình bày để tránh cherry-pick, không phải vì nó vượt trội.

## Bảng — Initial results (giữ nguyên 4 đặc trưng price-derived)

| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Random Forest | 0.9835 | 744 | 205 | 4.51 |
| XGBoost | 0.9916 | 430 | 141 | 3.25 |
| LightGBM | 0.9906 | 404 | 139 | 3.32 |
| CatBoost | 0.9902 | 458 | 148 | 3.31 |

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: leaky: psf, proj_avg_incl, mth_med_incl, price_pct_in_mth · split: temporal 80/20 · model: cả 4 họ mô hình · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Baseline comparison

| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Mean Baseline | -0.004 | 3,106 | 1,759 | 54.52 |
| Median Baseline | -0.000 | 3,069 | 1,742 | 56.27 |
| Linear Regression | 0.565 [0.548, 0.582] | 2,065 | 1,057 | 30.36 |

*Provenance — population: FULL_DATED (area imputed) (N=52,750, test=10,550) · prediction-time information: leak-free, past-only TE · split: temporal 80/20 · model: — · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42 · bootstrap 300 resamples.*

## Bảng — Model performance sau khi loại leakage

| Model | Test R² | RMSE ($) | MAE ($) | 95% CI (R²) |
|---|---|---|---|---|
| Random Forest | 0.692 | 1,609 | 791 | [0.679, 0.705] |
| XGBoost | 0.679 | 1,627 | 801 | [0.665, 0.692] |
| **LightGBM** | **0.694** | 1,587 | 781 | [0.681, 0.707] |
| CatBoost | 0.677 | 1,671 | 835 | [0.663, 0.689] |

*Provenance — population: FULL_DATED (area imputed) (N=52,750, test=10,550) · prediction-time information: leak-free, past-only TE · split: temporal 80/20 · model: — · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42 · bootstrap 300 resamples.*

## Bảng — Cross-validation stability (expanding window)

| Fold | R² | Train | Test | n train | n test |
|---|---|---|---|---|---|
| 1 | 0.6591 | 2019-01-10..2022-08-09 | 2022-08-09..2023-03-31 | 8,791 | 8,792 |
| 2 | 0.7044 | 2019-01-10..2023-03-31 | 2023-03-31..2023-10-20 | 17,583 | 8,792 |
| 3 | 0.6998 | 2019-01-10..2023-10-20 | 2023-10-20..2024-05-11 | 26,375 | 8,791 |
| 4 | 0.7248 | 2019-01-10..2024-05-11 | 2024-05-11..2024-11-01 | 35,166 | 8,792 |
| 5 | 0.6844 | 2019-01-10..2024-11-01 | 2024-11-01..2025-06-13 | 43,958 | 8,792 |
| **Mean ± SD** | **0.6945 ± 0.0245** (ddof=1; ddof=0 → 0.0219) | | | | |

*Provenance — population: FULL_DATED · prediction-time information: leak-free, TE mã hoá lại TRONG từng fold · split: rolling-origin, expanding window · model: Random Forest · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Cluster-specific vs global (CÙNG model capacity)

| Model | Low R² | Med R² | High R² | Global R² | Hybrid R² | ΔR² | 95% CI ghép cặp |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.340 | 0.737 | 0.793 | 0.692 | 0.694 | +0.0014 | [-0.0005, +0.0032] |
| XGBoost | 0.277 | 0.739 | 0.784 | 0.679 | 0.672 | -0.0068 | [-0.0123, -0.0013] |
| LightGBM | 0.305 | 0.735 | 0.796 | 0.694 | 0.682 | -0.0114 | [-0.0164, -0.0065] |
| CatBoost | 0.358 | 0.720 | 0.770 | 0.677 | 0.692 | +0.0151 | [+0.0124, +0.0178] |

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: cụm trên floorArea, bedrooms, bathrooms, floor_num, Property Type_e, region_e · split: temporal 80/20 · model: segment capacity: identical to global model · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Segmentation strategies vs global

| Strategy | R² | ΔR² | 95% CI ghép cặp | Kết luận (biên tương đương ±0.01) |
|---|---|---|---|---|
| **No Clustering (Global)** | **0.692** | — | — | tham chiếu |
| 2 Clusters | 0.694 | +0.0021 | [+0.0000, +0.0041] | tương đương (trong ±0.01) |
| 3 Clusters | 0.694 | +0.0014 | [-0.0005, +0.0032] | tương đương (trong ±0.01) |
| 4 Clusters | 0.693 | +0.0007 | [-0.0014, +0.0030] | tương đương (trong ±0.01) |
| 5 Clusters | 0.687 | -0.0054 | [-0.0082, -0.0025] | **giảm có ý nghĩa** |

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: leak-free, past-only TE · split: temporal 80/20 · model: Random Forest · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42 · paired bootstrap 2000 resamples.*

## Bảng — Routing-rule ablation (price-quantile segmentation)

Global tham chiếu: R² = 0.6923

| Quy tắc gán | R² | ΔR² | 95% CI ghép cặp |
|---|---|---|---|
| deployable (both routed by cross-fitted prediction) | 0.6863 | -0.0060 | [-0.0092, -0.0029] |
| oracle diagnostic (train routed by observed y) — NOT deployable | 0.5236 | -0.1687 | [-0.1874, -0.1506] |

> Con số **−0.204** trong bản thảo tương ứng với dòng *oracle* — quy tắc gán bất đối xứng (train theo y quan sát, test theo dự đoán), **không triển khai được**. Dưới quy tắc triển khai được, mức phạt nhỏ hơn một bậc độ lớn.

## Bảng — Leakage-threshold (τ) sensitivity

| τ | Correlation screen: #loại / R² | + Step 2b: #loại / R² |
|---|---|---|
| 0.70 | 1 / 0.7401 | 2 / 0.7205 |
| 0.75 | 1 / 0.7401 | 2 / 0.7205 |
| 0.80 | 1 / 0.7401 | 2 / 0.7205 |
| 0.85 | 0 / 0.9835 | 1 / 0.9823 |
| 0.90 | 0 / 0.9835 | 1 / 0.9823 |

> diagnostic table: leaky candidates are deliberately admitted to show what the correlation screen alone fails to remove

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: chủ ý nạp ứng viên rò rỉ · split: temporal 80/20 · model: LightGBM · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Statistical comparison (paired)

| So sánh | ΔR² | 95% CI ghép cặp | Wilcoxon p |
|---|---|---|---|
| 3-Cluster hybrid vs No Clustering | +0.0014 | [-0.0005, +0.0032] | 7.03e-09 |
| Random Forest vs XGBoost | +0.0137 | [+0.0083, +0.0188] | 2.77e-06 |
| Random Forest vs LightGBM | -0.0015 | [-0.0061, +0.0031] | 1.36e-01 |
| Random Forest vs CatBoost | +0.0156 | [+0.0098, +0.0216] | 2.87e-52 |
| Random Forest vs Linear Regression | +0.1270 | [+0.1113, +0.1433] | 0.00e+00 |

> ΔR² kèm CI **ghép cặp** (2000 resamples): CI của HIỆU hẹp hơn nhiều so với CI của từng mức R², nên hiệu ứng cỡ 0.003–0.01 mới phân giải được. Biên tương đương công bố trước: ±0.01.

## Bảng — Comparables encoding dưới các protocol đánh giá

| Protocol | R² | SD | MAE (SGD/tháng) | 95% CI |
|---|---|---|---|---|
| Strict temporal hold-out (80/20) | 0.835 | -- | 619 | [+0.824, +0.846] |
| Random 5-fold CV | 0.847 | 0.010 | -- | -- |
| Rolling-origin CV (expanding window) | 0.819 | 0.024 | -- | -- |

MAE = $4,000 median rent → **15.5%** của median rent tập này.

*Provenance — population: dated ∩ observed floor area (= listing-matched subset) (N=41,330) · prediction-time information: leak-free, past-only TE · split: ba protocol · model: Random Forest · python 3.10.21 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Availability / enrichment

| Subset | N | n test | R² | MAE ($) | 95% CI |
|---|---|---|---|---|---|
| Full dated population (area imputed) | 52,750 | 10,550 | 0.692 | 791 | [0.679, 0.706] |
| Observed-area / listing-matched subset | 41,330 | 8,266 | 0.835 | 619 | [0.823, 0.846] |
| Unobserved-area / unmatched subset | 11,420 | 2,284 | 0.187 | 1,436 | [0.135, 0.234] |

## MLP baseline

R² = **0.5884**. Cấu hình: 128-64, ReLU, alpha=1e-3, max_iter=200, early_stopping=True (single fixed configuration, no hyper-parameter search)

## Feature importance — top 15 (LightGBM, leak-free)

| # | Feature | Tỉ trọng |
|---|---|---|
| 1 | `area_x_postal` | 12.8% |
| 2 | `bed_x_postal` | 12.4% |
| 3 | `area_x_proj` | 11.1% |
| 4 | `Project Name_te` | 8.0% |
| 5 | `Property Type_e` | 7.0% |
| 6 | `Postal Code_te` | 7.0% |
| 7 | `floorArea` | 6.1% |
| 8 | `area_sq` | 6.0% |
| 9 | `district_te` | 4.7% |
| 10 | `floor_num` | 4.0% |
| 11 | `area_per_bed` | 3.5% |
| 12 | `bedrooms` | 2.9% |
| 13 | `total_rooms` | 2.8% |
| 14 | `days` | 2.4% |
| 15 | `rooms_to_area` | 1.7% |

Top 15 chiếm **92.4%** tổng importance.
