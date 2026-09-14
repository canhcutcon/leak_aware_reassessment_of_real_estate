# Bảng tái sinh — SNCS-D-26-00878
_Sinh từ `manifest.json` bởi `make_tables.py`. Môi trường khoá: python 3.10.18 · sklearn 1.7.2 · lightgbm 4.7.0 · xgboost 3.2.0 · catboost 1.2.10 · seed 42._

**Mọi con số dưới đây đến từ MỘT lần chạy của MỘT script trong MỘT môi trường.**

## Data flow

| Bước | Số bản ghi |
|---|---|
| Canonical file | 61,984 |
| Giá dương hợp lệ | 61,946 |
| Trong [0.5%, 99.5%] giá ($500–$36,000) | 61,346 |
| Có ngày giao dịch dùng được | 53,239 (85.9%) |
| Ngày bất hợp lý (<2018) → NaT | 2 |
| Có floorArea quan sát thật | 45,702 (74.5%) |

**Ba population dùng xuyên suốt bài:**

| Tên | N | Định nghĩa |
|---|---|---|
| CANONICAL | 61,346 | sau lọc giá |
| FULL_DATED | 52,716 | CANONICAL ∩ có ngày; floorArea **impute** |
| OBSERVED_AREA | 41,312 | FULL_DATED ∩ floorArea quan sát thật (= tập listing-matched) |
| UNOBSERVED_AREA | 11,404 | phần bù |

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
| Giá — mean | $4,382 | |
| Giá — median | $3,700 | |
| Giá — SD (ddof=1) | $3,124 | |
| Giá — range | $500 – $36,000 | |

*Provenance — population: property type trên toàn 61,984; giá trên 61,346 sau lọc · prediction-time information: n/a (mô tả) · split: n/a · model: n/a · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng mới — Leakage audit (Algorithm 1 + Step 2b)

τ = 0.8. Cặp pre-registered theo đơn vị đo: floorArea psf *

| Feature | \|r\| biên | Cơ chế rò rỉ | Quy tắc phát hiện | Loại bỏ |
|---|---|---|---|---|
| `psf` | 0.170 | reconstructs target via floorArea * psf (r=+0.86) | Step 2b (algebraic composition) | có |
| `proj_avg_incl` | 0.613 | group statistic contains the row's own target | Step 3 (aggregation incl. current obs) | có |
| `mth_med_incl` | 0.098 | group statistic contains the row's own target | Step 3 (aggregation incl. current obs) | có |
| `price_pct_in_mth` | 0.832 | marginal correlation with target; name matches derived-feature keyword; group statistic contains the row's own target | Step 1 (corr); Step 2 (keyword); Step 3 (aggregation incl. current obs) | có |

**Step 2b — algebraic composition (đánh giá trên hàng cả hai thành phần quan sát thật):**

| Cặp | n cả hai quan sát | corr trên hàng quan sát | corr nếu impute trước | Cờ |
|---|---|---|---|---|
| `floorArea * psf` | 45,615 | **+0.8606** | +0.6838 | CỜ |

> Median-imputation làm loãng quan hệ đại số và **che leak khỏi correlation screen**. Kiểm tra đại số phải chạy trên hàng quan sát thật.

## Bảng 4 — Cluster validation

| K | Silhouette | Davies-Bouldin | Calinski-Harabasz | WCSS |
|---|---|---|---|---|
| **2** | **0.622** | 0.521 | 80,068 | 11,555 |
| 3 | 0.595 | 0.510 | 139,333 | 4,806 |
| 4 | 0.541 | 0.524 | 166,794 | 2,909 |
| 5 | 0.538 | 0.525 | 188,825 | 2,001 |
| 6 | 0.537 | 0.517 | 210,488 | 1,467 |
| 7 | 0.523 | 0.544 | 230,115 | 1,133 |

*Provenance — population: CANONICAL (N=61,346) · prediction-time information: log-price only · split: n/a · model: K-means, n_init=10 · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng 5 — Cluster characteristics (nhãn K-means thật tại K=2)

> Nguồn: K-means labels at silhouette-maximising K=2. Đây là kết quả phân cụm, tách bạch với bảng *rule-based rent bands* bên dưới.

| Đặc điểm | Segment 1 | Segment 2 |
|---|---|---|
| Cluster size | 10,216 (16.7%) | 51,130 (83.3%) |
| Price range (SGD) | 500–2,288 | 2,300–36,000 |
| Mean price (SGD) | 1,278 | 5,002 |
| Avg. floor area (sqft) | 529.6 (n=10,216) | 928.2 (n=51,130) |
| Avg. bedrooms | 0.83 (n=10,216) | 1.97 (n=51,130) |

Biên giá do K-means sinh ra: [500, 2,288] · [2,300, 36,000]

*Provenance — population: CANONICAL (N=61,346) · prediction-time information: log-price only · split: n/a · model: K-means K=2 · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Phụ lục — Rule-based rent bands (ngưỡng thủ công, KHÔNG phải K-means)

> MANUAL price thresholds — descriptive only, NOT a clustering result

| Band | n | % | Mean price | Avg. floor area (sqft) | Avg. bedrooms |
|---|---|---|---|---|---|
| < $3,000 | 17,724 | 28.9% | $1,859 | 546.1 (n=17,724) | 0.96 (n=17,724) |
| $3,000 – $6,000 | 33,049 | 53.9% | $4,117 | 807.6 (n=33,049) | 1.87 (n=33,049) |
| > $6,000 | 10,573 | 17.2% | $9,438 | 1,560.7 (n=10,573) | 2.87 (n=10,573) |

Mức trùng khớp với K-means K=3: **76.3%** — hai cách phân đoạn KHÁC nhau; không được trình bày lẫn lộn.

## Hai mô hình dẫn đầu — có phân biệt được không?

| Mô hình | R² |
|---|---|
| Random Forest | 0.8363 |
| LightGBM | 0.8378 |

ΔR² = **-0.0015**, 95% CI ghép cặp **[-0.0058, +0.0028]** → **không phân biệt được**. Random Forest được chọn làm mô hình trình bày để tránh cherry-pick, không phải vì nó vượt trội.

## Độ nhạy với thứ tự bản ghi TRÙNG NGÀY

`Transaction Date` chỉ có độ phân giải ngày: **1,489** ngày phân biệt, median **38** giao dịch/ngày (max 103). Ranh giới 80/20 và thứ tự tích luỹ của encoding past-only vì thế không xác định duy nhất. Bảng dưới lặp lại phân tích với **10** hoán vị trong-ngày.

| Đại lượng | mean | SD | min | max | biên độ |
|---|---|---|---|---|---|
| `global::LightGBM` | +0.6951 | 0.0025 | +0.6910 | +0.6977 | 0.0067 |
| `global::XGBoost` | +0.6785 | 0.0077 | +0.6640 | +0.6897 | 0.0257 |
| `delta_k2::LightGBM` | +0.0049 | 0.0028 | +0.0000 | +0.0100 | 0.0100 |
| `delta_k2::XGBoost` | +0.0066 | 0.0080 | -0.0049 | +0.0195 | 0.0244 |
| `delta_k3::LightGBM` | -0.0050 | 0.0033 | -0.0104 | -0.0004 | 0.0100 |
| `delta_k3::XGBoost` | +0.0056 | 0.0115 | -0.0103 | +0.0249 | 0.0351 |
| `observed_area_temporal_r2` | +0.8373 | 0.0016 | +0.8342 | +0.8395 | 0.0052 |
| `observed_area_mae_sgd` | +606.6134 | 5.1932 | +598.4598 | +616.8570 | 18.3972 |

> **Sàn nhiễu này giới hạn mọi khẳng định về hiệu ứng.** Biên độ do tie-break vượt quá phần lớn hiệu ứng segmentation được báo cáo, nên không hiệu ứng nào trong số đó phân giải được trên nhiễu triển khai.

## Bảng — Initial results (giữ nguyên 4 đặc trưng price-derived)

| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Random Forest | 0.9846 | 630 | 194 | 4.37 |
| XGBoost | 0.9916 | 390 | 142 | 3.27 |
| LightGBM | 0.9903 | 393 | 141 | 3.33 |
| CatBoost | 0.9908 | 430 | 146 | 3.24 |

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: leaky: psf, proj_avg_incl, mth_med_incl, price_pct_in_mth · split: temporal 80/20 · model: cả 4 họ mô hình · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Baseline comparison

| Model | R² | RMSE ($) | MAE ($) | MAPE (%) |
|---|---|---|---|---|
| Mean Baseline | -0.004 | 3,030 | 1,746 | 54.44 |
| Median Baseline | -0.000 | 2,992 | 1,729 | 56.20 |
| Linear Regression | 0.568 [0.550, 0.584] | 1,958 | 1,043 | 30.27 |

*Provenance — population: FULL_DATED (area imputed) (N=52,716, test=10,544) · prediction-time information: leak-free, past-only TE · split: temporal 80/20 · model: — · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42 · bootstrap 300 resamples.*

## Bảng — Model performance sau khi loại leakage

| Model | Test R² | RMSE ($) | MAE ($) | 95% CI (R²) |
|---|---|---|---|---|
| **Random Forest** | **0.697** | 1,488 | 774 | [0.684, 0.710] |
| XGBoost | 0.672 | 1,518 | 784 | [0.657, 0.686] |
| LightGBM | 0.693 | 1,486 | 778 | [0.681, 0.708] |
| CatBoost | 0.680 | 1,557 | 822 | [0.665, 0.695] |

*Provenance — population: FULL_DATED (area imputed) (N=52,716, test=10,544) · prediction-time information: leak-free, past-only TE · split: temporal 80/20 · model: — · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42 · bootstrap 300 resamples.*

## Bảng — Cross-validation stability (expanding window)

| Fold | R² | Train | Test | n train | n test |
|---|---|---|---|---|---|
| 1 | 0.6590 | 2019-01-10..2022-08-09 | 2022-08-09..2023-04-01 | 8,786 | 8,786 |
| 2 | 0.7033 | 2019-01-10..2023-04-01 | 2023-04-01..2023-10-20 | 17,572 | 8,786 |
| 3 | 0.7004 | 2019-01-10..2023-10-20 | 2023-10-20..2024-05-11 | 26,358 | 8,786 |
| 4 | 0.7251 | 2019-01-10..2024-05-11 | 2024-05-11..2024-11-01 | 35,144 | 8,786 |
| 5 | 0.6911 | 2019-01-10..2024-11-01 | 2024-11-01..2025-06-13 | 43,930 | 8,786 |
| **Mean ± SD** | **0.6958 ± 0.0240** (ddof=1; ddof=0 → 0.0215) | | | | |

*Provenance — population: FULL_DATED · prediction-time information: leak-free, TE mã hoá lại TRONG từng fold · split: rolling-origin, expanding window · model: Random Forest · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Cluster-specific vs global (CÙNG model capacity)

| Model | Low R² | Med R² | High R² | Global R² | Hybrid R² | ΔR² | 95% CI ghép cặp |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.339 | 0.737 | 0.801 | 0.697 | 0.696 | -0.0017 | [-0.0040, +0.0008] |
| XGBoost | 0.326 | 0.742 | 0.802 | 0.672 | 0.693 | +0.0205 | [+0.0154, +0.0254] |
| LightGBM | 0.328 | 0.734 | 0.805 | 0.693 | 0.692 | -0.0012 | [-0.0054, +0.0027] |
| CatBoost | 0.362 | 0.719 | 0.775 | 0.680 | 0.695 | +0.0148 | [+0.0115, +0.0181] |

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: cụm trên floorArea, bedrooms, bathrooms, floor_num, Property Type_e, region_e · split: temporal 80/20 · model: segment capacity: identical to global model · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Segmentation strategies vs global

| Strategy | R² | ΔR² | 95% CI ghép cặp | Kết luận (biên tương đương ±0.01) |
|---|---|---|---|---|
| **No Clustering (Global)** | **0.697** | — | — | tham chiếu |
| 2 Clusters | 0.698 | +0.0011 | [-0.0007, +0.0030] | tương đương (trong ±0.01) |
| 3 Clusters | 0.696 | -0.0017 | [-0.0041, +0.0006] | tương đương (trong ±0.01) |
| 4 Clusters | 0.690 | -0.0069 | [-0.0096, -0.0041] | **giảm có ý nghĩa** |
| 5 Clusters | 0.692 | -0.0055 | [-0.0078, -0.0032] | **giảm có ý nghĩa** |

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: leak-free, past-only TE · split: temporal 80/20 · model: Random Forest · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42 · paired bootstrap 2000 resamples.*

## Bảng — Routing-rule ablation (price-quantile segmentation)

Global tham chiếu: R² = 0.6973

| Quy tắc gán | R² | ΔR² | 95% CI ghép cặp |
|---|---|---|---|
| deployable (both routed by cross-fitted prediction) | 0.6913 | -0.0060 | [-0.0087, -0.0034] |
| oracle diagnostic (train routed by observed y) — NOT deployable | 0.5451 | -0.1522 | [-0.1702, -0.1347] |

> Con số **−0.204** trong bản thảo tương ứng với dòng *oracle* — quy tắc gán bất đối xứng (train theo y quan sát, test theo dự đoán), **không triển khai được**. Dưới quy tắc triển khai được, mức phạt nhỏ hơn một bậc độ lớn.

## Bảng — Leakage-threshold (τ) sensitivity

| τ | Correlation screen: #loại / R² | + Step 2b: #loại / R² |
|---|---|---|
| 0.70 | 1 / 0.7431 | 2 / 0.7259 |
| 0.75 | 1 / 0.7431 | 2 / 0.7259 |
| 0.80 | 1 / 0.7431 | 2 / 0.7259 |
| 0.85 | 0 / 0.9846 | 1 / 0.9836 |
| 0.90 | 0 / 0.9846 | 1 / 0.9836 |

> diagnostic table: leaky candidates are deliberately admitted to show what the correlation screen alone fails to remove

*Provenance — population: FULL_DATED (area imputed) · prediction-time information: chủ ý nạp ứng viên rò rỉ · split: temporal 80/20 · model: LightGBM · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Statistical comparison (paired)

| So sánh | ΔR² | 95% CI ghép cặp | Wilcoxon p |
|---|---|---|---|
| 3-Cluster hybrid vs No Clustering | -0.0017 | [-0.0040, +0.0008] | 3.50e-03 |
| Random Forest vs XGBoost | +0.0252 | [+0.0187, +0.0316] | 4.27e-06 |
| Random Forest vs LightGBM | +0.0039 | [-0.0007, +0.0085] | 9.51e-12 |
| Random Forest vs CatBoost | +0.0174 | [+0.0118, +0.0228] | 1.68e-51 |
| Random Forest vs Linear Regression | +0.1290 | [+0.1129, +0.1446] | 0.00e+00 |

> ΔR² kèm CI **ghép cặp** (2000 resamples): CI của HIỆU hẹp hơn nhiều so với CI của từng mức R², nên hiệu ứng cỡ 0.003–0.01 mới phân giải được. Biên tương đương công bố trước: ±0.01.

## Bảng — Comparables encoding dưới các protocol đánh giá

| Protocol | R² | SD | MAE (SGD/tháng) | 95% CI |
|---|---|---|---|---|
| Strict temporal hold-out (80/20) | 0.836 | -- | 610 | [+0.825, +0.846] |
| Random 5-fold CV | 0.847 | 0.004 | -- | -- |
| Rolling-origin CV (expanding window) | 0.819 | 0.022 | -- | -- |

MAE = $4,000 median rent → **15.3%** của median rent tập này.

*Provenance — population: dated ∩ observed floor area (= listing-matched subset) (N=41,312) · prediction-time information: leak-free, past-only TE · split: ba protocol · model: Random Forest · python 3.10.18 / sklearn 1.7.2 / lightgbm 4.7.0 / xgboost 3.2.0 / catboost 1.2.10 · seed 42.*

## Bảng — Availability / enrichment

Coverage: **45,985 / 61,984 = 74.2%** (khớp theo project name; 2,960 project trong 36,027 listing; listing có cột postal code: False).

| Nhóm | n | mean | median |
|---|---|---|---|
| Matched | 45,702 | $4,616 | $4,000 |
| Unmatched | 15,644 | $3,696 | $3,000 |

| Subset | N | n test | R² | MAE ($) | 95% CI |
|---|---|---|---|---|---|
| Full dated population (area imputed) | 52,716 | 10,544 | 0.697 | 774 | [0.684, 0.710] |
| Observed-area / listing-matched subset | 41,312 | 8,263 | 0.836 | 610 | [0.824, 0.848] |
| Unobserved-area / unmatched subset | 11,404 | 2,281 | 0.237 | 1,351 | [0.187, 0.280] |

## MLP baseline

R² = **0.6211**. Cấu hình: 128-64, ReLU, alpha=1e-3, max_iter=200, early_stopping=True (single fixed configuration, no hyper-parameter search)

## Feature importance — top 15 (LightGBM, leak-free)

| # | Feature | Tỉ trọng |
|---|---|---|
| 1 | `bed_x_postal` | 13.0% |
| 2 | `area_x_postal` | 12.2% |
| 3 | `area_x_proj` | 11.4% |
| 4 | `Project Name_te` | 8.0% |
| 5 | `Property Type_e` | 7.4% |
| 6 | `Postal Code_te` | 7.0% |
| 7 | `floorArea` | 5.9% |
| 8 | `area_sq` | 5.9% |
| 9 | `district_te` | 4.5% |
| 10 | `floor_num` | 3.8% |
| 11 | `area_per_bed` | 3.7% |
| 12 | `bedrooms` | 3.0% |
| 13 | `total_rooms` | 2.8% |
| 14 | `days` | 2.4% |
| 15 | `rooms_to_area` | 1.6% |

Top 15 chiếm **92.4%** tổng importance.
