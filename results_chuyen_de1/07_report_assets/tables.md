# Bảng số liệu Chuyên đề 1
Sinh tự động bởi `chuyen_de1/make_report_assets.py` ngày 27/10/2026. Mọi số lấy từ `results_chuyen_de1/`; không chép tay.

## Bảng 1. Luồng mẫu

| Bước | Số dòng còn lại | Bị loại ở bước này |
|---|---|---|
| Toàn bộ dòng giao dịch CEA | 61.984 | 0 |
| Giá parse được và > 0 | 61.946 | 38 |
| và ngày giao dịch parse được | 53.239 | 8.707 |
| và ngày >= 2018-01-01 | 53.237 | 2 |
| và Sale/Rental Type ∈ ['Whole Rental'] — MẪU CHÍNH | 50.380 | 2.857 |

Ngoài luồng chính: bị loại ở bước 4 — Sale/Rental Type = New Sale: 220; bị loại ở bước 4 — Sale/Rental Type = Room Rental: 2.637; mẫu chính có ghép được tin đăng (nhánh làm giàu): 40.060; mẫu chính không ghép được — giữ lại, cờ listing_matched=0: 10.320; mẫu chính có floorArea > 0 từ tin đăng (≈ tập 'matched' cũ): 40.060.

## Bảng 2. Mô tả mẫu chính theo loại hình

Mẫu chính: 50.380 giao dịch thuê nguyên căn, 10/01/2019–13/06/2025.

| Loại hình | n | Trung vị (SGD/tháng) | P25–P75 (SGD/tháng) | P5–P95 (SGD/tháng) |
|---|---|---|---|---|
| Toàn mẫu | 50.380 | 3.700 | 2.900–5.000 | 950–9.300 |
| Condominium/Apartments | 34.843 | 4.200 | 3.300–5.500 | 2.300–9.500 |
| Executive Condominium | 84 | 4.100 | 3.638–4.812 | 2.398–9.365 |
| HDB | 13.801 | 2.800 | 1.250–3.400 | 675–4.200 |
| Landed | 1.594 | 7.800 | 5.500–11.000 | 1.500–24.605 |
| Strata-Landed | 58 | 8.000 | 7.000–10.500 | 5.662–16.000 |

## Bảng 3. Chia dữ liệu theo thời gian (cắt theo ngày nguyên)

| Split | Train | n train | Test | n test |
|---|---|---|---|---|
| holdout | 10/01/2019–05/09/2024 | 40.335 | 06/09/2024–13/06/2025 | 10.045 |
| cv1 | 10/01/2019–16/06/2022 | 6.728 | 17/06/2022–07/12/2022 | 6.719 |
| cv2 | 10/01/2019–07/12/2022 | 13.447 | 08/12/2022–01/06/2023 | 6.742 |
| cv3 | 10/01/2019–01/06/2023 | 20.189 | 02/06/2023–27/10/2023 | 6.710 |
| cv4 | 10/01/2019–27/10/2023 | 26.899 | 28/10/2023–08/04/2024 | 6.715 |
| cv5 | 10/01/2019–08/04/2024 | 33.614 | 09/04/2024–05/09/2024 | 6.721 |

Hold-out bị khóa: chọn K, cấu hình và nhánh làm giàu chỉ dựa trên cv1–cv5.

## Bảng 4. Hiệu năng trên hold-out, tập đặc trưng CEA-only

Toàn test n = 10.045; test trong ngưỡng giá học từ train n = 9.986. Giá dự đoán = exp(ẑ) − 1 với ẑ là dự đoán trên log(1 + giá), chưa hiệu chỉnh sai lệch; cột smearing dùng exp(ẑ) × S − 1, S theo Duan (1983) [SEMINAL — định nghĩa gốc] ước lượng từ phần dư ngoài mẫu trong train. Cấu hình mô hình cố định, không tìm siêu tham số.

| Mô hình | R² (log) | R² (giá) | MAE (SGD/tháng) | RMSE (SGD/tháng) | MAE sau smearing (SGD/tháng) | R² (log), test trong ngưỡng | MAE (SGD/tháng), test trong ngưỡng | Thời gian fit (s) |
|---|---|---|---|---|---|---|---|---|
| Median baseline | -0,101 | -0,124 | 1.671 | 3.386 | 1.774 | -0,098 | 1.532 | 0,0 |
| Linear regression | 0,372 | 0,277 | 1.306 | 2.716 | 1.377 | 0,393 | 1.179 | 0,0 |
| Random Forest | 0,594 | 0,454 | 1.011 | 2.360 | 1.067 | 0,606 | 894 | 1,5 |
| XGBoost | 0,582 | 0,451 | 1.001 | 2.366 | 1.024 | 0,595 | 883 | 0,6 |
| LightGBM | 0,606 | 0,477 | 975 | 2.310 | 1.012 | 0,619 | 859 | 4,3 |
| CatBoost | 0,601 | 0,480 | 991 | 2.303 | 1.027 | 0,609 | 878 | 1,2 |

## Bảng 5. Rolling-origin CV 5 fold trên phần dev

SD là độ lệch chuẩn mẫu qua các fold thực tế. Ghi chú: hồi quy tuyến tính có dự đoán ngoại suy cực lớn ở fold cv2 nên MAE thang giá không có ý nghĩa; R² (log) vẫn hợp lệ.

| Tập đặc trưng | Mô hình | Số fold | R² (log), TB ± SD | MAE (SGD/tháng), TB ± SD |
|---|---|---|---|---|
| CEA-only | Median baseline | 5 | -0,031 ± 0,043 | 1.867 ± 171 |
| CEA-only | Linear regression | 5 | 0,377 ± 0,041 | — (xem ghi chú) |
| CEA-only | Random Forest | 5 | 0,529 ± 0,019 | 1.260 ± 143 |
| CEA-only | XGBoost | 5 | 0,517 ± 0,037 | 1.255 ± 154 |
| CEA-only | LightGBM | 5 | 0,524 ± 0,032 | 1.263 ± 182 |
| CEA-only | CatBoost | 5 | 0,545 ± 0,019 | 1.231 ± 152 |
| CEA + cấu trúc tòa | Median baseline | 5 | -0,031 ± 0,043 | 1.867 ± 171 |
| CEA + cấu trúc tòa | Linear regression | 5 | 0,405 ± 0,032 | — (xem ghi chú) |
| CEA + cấu trúc tòa | Random Forest | 5 | 0,538 ± 0,016 | 1.238 ± 135 |
| CEA + cấu trúc tòa | XGBoost | 5 | 0,522 ± 0,036 | 1.236 ± 151 |
| CEA + cấu trúc tòa | LightGBM | 5 | 0,536 ± 0,034 | 1.232 ± 175 |
| CEA + cấu trúc tòa | CatBoost | 5 | 0,550 ± 0,019 | 1.215 ± 146 |
| CEA + cấu trúc + mức giá chào | Median baseline | 5 | -0,031 ± 0,043 | 1.867 ± 171 |
| CEA + cấu trúc + mức giá chào | Linear regression | 5 | 0,407 ± 0,031 | — (xem ghi chú) |
| CEA + cấu trúc + mức giá chào | Random Forest | 5 | 0,540 ± 0,013 | 1.231 ± 136 |
| CEA + cấu trúc + mức giá chào | XGBoost | 5 | 0,530 ± 0,041 | 1.225 ± 161 |
| CEA + cấu trúc + mức giá chào | LightGBM | 5 | 0,538 ± 0,038 | 1.225 ± 188 |
| CEA + cấu trúc + mức giá chào | CatBoost | 5 | 0,556 ± 0,017 | 1.201 ± 141 |
| Ghép cũ, chọn tin ngẫu nhiên | Median baseline | 5 | -0,031 ± 0,043 | 1.867 ± 171 |
| Ghép cũ, chọn tin ngẫu nhiên | Linear regression | 5 | 0,384 ± 0,037 | — (xem ghi chú) |
| Ghép cũ, chọn tin ngẫu nhiên | Random Forest | 5 | 0,529 ± 0,017 | 1.262 ± 142 |
| Ghép cũ, chọn tin ngẫu nhiên | XGBoost | 5 | 0,525 ± 0,035 | 1.243 ± 150 |
| Ghép cũ, chọn tin ngẫu nhiên | LightGBM | 5 | 0,530 ± 0,031 | 1.249 ± 170 |
| Ghép cũ, chọn tin ngẫu nhiên | CatBoost | 5 | 0,546 ± 0,021 | 1.229 ± 152 |
| Ghép cũ, chọn tin theo giá thật | Median baseline | 5 | -0,031 ± 0,043 | 1.867 ± 171 |
| Ghép cũ, chọn tin theo giá thật | Linear regression | 5 | 0,505 ± 0,048 | — (xem ghi chú) |
| Ghép cũ, chọn tin theo giá thật | Random Forest | 5 | 0,686 ± 0,027 | 882 ± 127 |
| Ghép cũ, chọn tin theo giá thật | XGBoost | 5 | 0,684 ± 0,045 | 865 ± 130 |
| Ghép cũ, chọn tin theo giá thật | LightGBM | 5 | 0,687 ± 0,039 | 877 ± 148 |
| Ghép cũ, chọn tin theo giá thật | CatBoost | 5 | 0,687 ± 0,022 | 890 ± 106 |

## Bảng 6. So sánh ghép cặp giữa các điều kiện thông tin (hold-out)

Cùng dòng test, cùng mô hình. CI percentile, bootstrap 2.000 lần theo cụm tòa/dự án; chưa tính phụ thuộc thời gian, chưa hiệu chỉnh so sánh bội. Hàng 'leak_control_old_match' là đối chứng rò rỉ, không phải mô hình triển khai.

| Quần thể | Mô hình | So sánh | ΔR² (log) | CI 95% (cụm tòa) | ΔMAE (SGD/tháng) | CI 95% ΔMAE (cụm tòa) |
|---|---|---|---|---|---|---|
| Toàn test | Random Forest | cea_struct − cea_only | -0,0044 | [-0,0139; 0,0041] | 2,4 | [-8,0; 13,4] |
| Toàn test | Random Forest | cea_struct_price − cea_only | -0,0013 | [-0,0080; 0,0062] | -2,5 | [-13,5; 7,9] |
| Toàn test | Random Forest | cea_struct_price − cea_struct | 0,0030 | [-0,0020; 0,0095] | -4,9 | [-11,4; 0,8] |
| Toàn test | Random Forest | leak_control_old_match − cea_only | 0,1528 | [0,1342; 0,1725] | -303,6 | [-333,9; -273,9] |
| Toàn test | Random Forest | control_random_pick − cea_only | 0,0015 | [-0,0037; 0,0069] | 3,9 | [-4,1; 12,1] |
| Toàn test | Random Forest | leak_control_old_match − control_random_pick | 0,1514 | [0,1327; 0,1707] | -307,6 | [-337,3; -277,7] |
| Toàn test | XGBoost | cea_struct − cea_only | 0,0075 | [0,0010; 0,0143] | -14,0 | [-21,5; -6,4] |
| Toàn test | XGBoost | cea_struct_price − cea_only | 0,0114 | [0,0039; 0,0194] | -19,1 | [-28,1; -10,4] |
| Toàn test | XGBoost | cea_struct_price − cea_struct | 0,0039 | [-0,0013; 0,0089] | -5,0 | [-11,9; 1,8] |
| Toàn test | XGBoost | leak_control_old_match − cea_only | 0,1620 | [0,1417; 0,1836] | -294,2 | [-326,3; -263,6] |
| Toàn test | XGBoost | control_random_pick − cea_only | 0,0119 | [0,0050; 0,0198] | -12,5 | [-19,1; -6,1] |
| Toàn test | XGBoost | leak_control_old_match − control_random_pick | 0,1501 | [0,1312; 0,1698] | -281,7 | [-313,0; -251,9] |
| Toàn test | LightGBM | cea_struct − cea_only | -0,0018 | [-0,0106; 0,0058] | -0,2 | [-8,6; 8,4] |
| Toàn test | LightGBM | cea_struct_price − cea_only | 0,0069 | [-0,0002; 0,0154] | -12,0 | [-21,9; -2,9] |
| Toàn test | LightGBM | cea_struct_price − cea_struct | 0,0086 | [0,0022; 0,0160] | -11,9 | [-19,5; -5,0] |
| Toàn test | LightGBM | leak_control_old_match − cea_only | 0,1540 | [0,1353; 0,1746] | -283,8 | [-314,3; -253,7] |
| Toàn test | LightGBM | control_random_pick − cea_only | 0,0078 | [0,0032; 0,0128] | -4,0 | [-9,6; 1,4] |
| Toàn test | LightGBM | leak_control_old_match − control_random_pick | 0,1462 | [0,1277; 0,1653] | -279,9 | [-310,3; -249,6] |
| Toàn test | CatBoost | cea_struct − cea_only | -0,0002 | [-0,0077; 0,0069] | -2,3 | [-12,6; 7,4] |
| Toàn test | CatBoost | cea_struct_price − cea_only | 0,0079 | [0,0013; 0,0156] | -11,5 | [-22,5; -1,1] |
| Toàn test | CatBoost | cea_struct_price − cea_struct | 0,0081 | [0,0041; 0,0131] | -9,1 | [-15,8; -2,8] |
| Toàn test | CatBoost | leak_control_old_match − cea_only | 0,1400 | [0,1220; 0,1592] | -250,2 | [-281,2; -220,6] |
| Toàn test | CatBoost | control_random_pick − cea_only | 0,0027 | [-0,0014; 0,0074] | -3,4 | [-9,7; 2,3] |
| Toàn test | CatBoost | leak_control_old_match − control_random_pick | 0,1373 | [0,1196; 0,1556] | -246,7 | [-276,0; -218,7] |
| Dòng ghép được theo title | Random Forest | cea_struct − cea_only | -0,0008 | [-0,0174; 0,0133] | -6,8 | [-21,6; 7,5] |
| Dòng ghép được theo title | Random Forest | cea_struct_price − cea_only | 0,0119 | [0,0010; 0,0244] | -20,0 | [-35,8; -6,2] |
| Dòng ghép được theo title | Random Forest | cea_struct_price − cea_struct | 0,0127 | [0,0044; 0,0240] | -13,2 | [-22,4; -5,0] |
| Dòng ghép được theo title | Random Forest | leak_control_old_match − cea_only | 0,2487 | [0,2208; 0,2796] | -421,1 | [-461,0; -383,5] |
| Dòng ghép được theo title | Random Forest | control_random_pick − cea_only | 0,0007 | [-0,0053; 0,0072] | 1,0 | [-10,1; 11,2] |
| Dòng ghép được theo title | Random Forest | leak_control_old_match − control_random_pick | 0,2480 | [0,2204; 0,2781] | -422,1 | [-460,8; -385,3] |
| Dòng ghép được theo title | XGBoost | cea_struct − cea_only | 0,0169 | [0,0067; 0,0286] | -27,3 | [-38,2; -17,2] |
| Dòng ghép được theo title | XGBoost | cea_struct_price − cea_only | 0,0279 | [0,0163; 0,0423] | -37,2 | [-51,0; -25,3] |
| Dòng ghép được theo title | XGBoost | cea_struct_price − cea_struct | 0,0110 | [0,0045; 0,0178] | -9,8 | [-18,8; -1,2] |
| Dòng ghép được theo title | XGBoost | leak_control_old_match − cea_only | 0,2548 | [0,2239; 0,2885] | -403,3 | [-443,4; -364,5] |
| Dòng ghép được theo title | XGBoost | control_random_pick − cea_only | 0,0112 | [0,0046; 0,0184] | -15,8 | [-23,5; -8,1] |
| Dòng ghép được theo title | XGBoost | leak_control_old_match − control_random_pick | 0,2436 | [0,2129; 0,2748] | -387,5 | [-426,6; -349,0] |
| Dòng ghép được theo title | LightGBM | cea_struct − cea_only | 0,0056 | [-0,0093; 0,0193] | -14,8 | [-25,9; -3,6] |
| Dòng ghép được theo title | LightGBM | cea_struct_price − cea_only | 0,0258 | [0,0142; 0,0406] | -35,1 | [-49,3; -21,5] |
| Dòng ghép được theo title | LightGBM | cea_struct_price − cea_struct | 0,0202 | [0,0101; 0,0326] | -20,3 | [-32,0; -9,8] |
| Dòng ghép được theo title | LightGBM | leak_control_old_match − cea_only | 0,2419 | [0,2127; 0,2731] | -391,3 | [-431,3; -354,5] |
| Dòng ghép được theo title | LightGBM | control_random_pick − cea_only | 0,0059 | [0,0010; 0,0117] | -4,3 | [-11,2; 2,2] |
| Dòng ghép được theo title | LightGBM | leak_control_old_match − control_random_pick | 0,2360 | [0,2075; 0,2659] | -387,1 | [-425,4; -351,0] |
| Dòng ghép được theo title | CatBoost | cea_struct − cea_only | 0,0086 | [-0,0049; 0,0214] | -12,7 | [-26,3; 1,2] |
| Dòng ghép được theo title | CatBoost | cea_struct_price − cea_only | 0,0228 | [0,0113; 0,0359] | -27,7 | [-42,5; -13,2] |
| Dòng ghép được theo title | CatBoost | cea_struct_price − cea_struct | 0,0141 | [0,0069; 0,0224] | -15,0 | [-24,9; -6,3] |
| Dòng ghép được theo title | CatBoost | leak_control_old_match − cea_only | 0,2251 | [0,1970; 0,2559] | -350,1 | [-387,3; -312,3] |
| Dòng ghép được theo title | CatBoost | control_random_pick − cea_only | 0,0061 | [0,0014; 0,0116] | -7,3 | [-16,0; 0,3] |
| Dòng ghép được theo title | CatBoost | leak_control_old_match − control_random_pick | 0,2191 | [0,1911; 0,2478] | -342,7 | [-379,0; -306,6] |

## Bảng 7. Hold-out theo loại hình — Random Forest

R² trong từng nhóm đo biến thiên giá BÊN TRONG nhóm, nên thấp hơn R² toàn test.

| Tập đặc trưng | Loại hình | n test | R² (log) | MAE (SGD/tháng) |
|---|---|---|---|---|
| CEA-only | Condominium/Apartments | 7.587 | 0,604 | 1.004 |
| CEA-only | HDB | 2.084 | -0,021 | 630 |
| CEA-only | Landed | 298 | 0,251 | 3.897 |
| CEA-only | Executive Condominium | 47 | 0,586 | 566 |
| CEA-only | Strata-Landed | 29 | 0,358 | 1.472 |
| CEA + cấu trúc tòa | Condominium/Apartments | 7.587 | 0,600 | 1.004 |
| CEA + cấu trúc tòa | HDB | 2.084 | -0,012 | 628 |
| CEA + cấu trúc tòa | Landed | 298 | 0,215 | 3.971 |
| CEA + cấu trúc tòa | Executive Condominium | 47 | 0,585 | 577 |
| CEA + cấu trúc tòa | Strata-Landed | 29 | -0,003 | 1.699 |
| CEA + cấu trúc + mức giá chào | Condominium/Apartments | 7.587 | 0,610 | 994 |
| CEA + cấu trúc + mức giá chào | HDB | 2.084 | -0,039 | 642 |
| CEA + cấu trúc + mức giá chào | Landed | 298 | 0,200 | 3.951 |
| CEA + cấu trúc + mức giá chào | Executive Condominium | 47 | 0,539 | 603 |
| CEA + cấu trúc + mức giá chào | Strata-Landed | 29 | -0,058 | 1.653 |
| Ghép cũ, chọn tin theo giá thật | Condominium/Apartments | 7.587 | 0,829 | 616 |
| Ghép cũ, chọn tin theo giá thật | HDB | 2.084 | 0,058 | 591 |
| Ghép cũ, chọn tin theo giá thật | Landed | 298 | 0,276 | 3.793 |
| Ghép cũ, chọn tin theo giá thật | Executive Condominium | 47 | 0,737 | 357 |
| Ghép cũ, chọn tin theo giá thật | Strata-Landed | 29 | -0,627 | 1.933 |
| Ghép cũ, chọn tin ngẫu nhiên | Condominium/Apartments | 7.587 | 0,608 | 1.006 |
| Ghép cũ, chọn tin ngẫu nhiên | HDB | 2.084 | -0,037 | 640 |
| Ghép cũ, chọn tin ngẫu nhiên | Landed | 298 | 0,272 | 3.862 |
| Ghép cũ, chọn tin ngẫu nhiên | Executive Condominium | 47 | 0,576 | 592 |
| Ghép cũ, chọn tin ngẫu nhiên | Strata-Landed | 29 | 0,025 | 1.709 |

## Bảng 8. Permutation importance — Random Forest, CEA-only

| Đặc trưng | Giảm R² (log), TB | SD |
|---|---|---|
| TE dự án (giá lịch sử) | 0,2341 | 0,0046 |
| TE mã bưu chính | 0,1651 | 0,0052 |
| Số giao dịch trước, cùng mã bưu chính | 0,0766 | 0,0034 |
| Loại hình | 0,0564 | 0,0026 |
| TE khu bưu chính (2 số đầu) | 0,0469 | 0,0027 |
| Số giao dịch trước, cùng dự án | 0,0352 | 0,0026 |
| Tầng | 0,0213 | 0,0020 |
| Quận bưu chính D01–D28 | 0,0189 | 0,0017 |
| Thiếu tên dự án (NIL) | 0,0017 | 0,0005 |
| Mùa vụ (cos tháng) | 0,0006 | 0,0004 |
| Năm | -0,0000 | 0,0000 |
| Số ngày từ đầu train | -0,0000 | 0,0000 |
| Mùa vụ (sin tháng) | -0,0001 | 0,0004 |

## Bảng 9. Chọn K cho mô hình phân khúc trên CV (phân khúc − toàn cục)

Tập đặc trưng CEA-only; cùng cấu hình mô hình cho toàn cục và từng cụm; cụm < 500 dòng train dùng mô hình toàn cục. K chọn theo R² (log) trung bình lớn nhất qua 5 fold.

| Mô hình | Cách gán cụm | K | ΔR² (log) TB ± SD qua fold |
|---|---|---|---|
| LightGBM | Dải giá dự đoán (ngưỡng phân vị) | 2 | -0,0096 ± 0,0304 |
| LightGBM | Dải giá dự đoán (ngưỡng phân vị) | 3 | -0,0223 ± 0,0255 |
| LightGBM | Dải giá dự đoán (ngưỡng phân vị) | 4 | -0,0292 ± 0,0154 |
| LightGBM | Dải giá dự đoán (ngưỡng phân vị) | 5 | -0,0372 ± 0,0170 |
| LightGBM | K-Means trên đặc trưng đầu vào | 2 | -0,0066 ± 0,0225 |
| LightGBM | K-Means trên đặc trưng đầu vào | 3 | -0,0100 ± 0,0240 |
| LightGBM | K-Means trên đặc trưng đầu vào | 4 | -0,0117 ± 0,0249 |
| LightGBM | K-Means trên đặc trưng đầu vào | 5 | -0,0125 ± 0,0246 |
| LightGBM | K-Means trên giá dự đoán | 2 | -0,0090 ± 0,0256 |
| LightGBM | K-Means trên giá dự đoán | 3 | -0,0257 ± 0,0200 |
| LightGBM | K-Means trên giá dự đoán | 4 | -0,0252 ± 0,0210 |
| LightGBM | K-Means trên giá dự đoán | 5 | -0,0294 ± 0,0244 |
| Random Forest | Dải giá dự đoán (ngưỡng phân vị) | 2 | -0,0013 ± 0,0066 |
| Random Forest | Dải giá dự đoán (ngưỡng phân vị) | 3 | -0,0034 ± 0,0048 |
| Random Forest | Dải giá dự đoán (ngưỡng phân vị) | 4 | -0,0047 ± 0,0075 |
| Random Forest | Dải giá dự đoán (ngưỡng phân vị) | 5 | -0,0030 ± 0,0076 |
| Random Forest | K-Means trên đặc trưng đầu vào | 2 | -0,0035 ± 0,0054 |
| Random Forest | K-Means trên đặc trưng đầu vào | 3 | -0,0020 ± 0,0048 |
| Random Forest | K-Means trên đặc trưng đầu vào | 4 | -0,0019 ± 0,0047 |
| Random Forest | K-Means trên đặc trưng đầu vào | 5 | -0,0034 ± 0,0031 |
| Random Forest | K-Means trên giá dự đoán | 2 | -0,0031 ± 0,0080 |
| Random Forest | K-Means trên giá dự đoán | 3 | 0,0001 ± 0,0095 |
| Random Forest | K-Means trên giá dự đoán | 4 | -0,0025 ± 0,0077 |
| Random Forest | K-Means trên giá dự đoán | 5 | -0,0056 ± 0,0076 |

## Bảng 10. Phân khúc − toàn cục trên hold-out (K đã chọn trên CV)

Hàng Oracle dùng giá thật của dòng test để gán cụm: chỉ để mô tả, không triển khai được. CI chứa 0 nghĩa là chưa có bằng chứng khác biệt trong thiết kế này.

| Mô hình | Cách gán cụm | K | R² toàn cục | R² phân khúc | ΔR² (log) | CI 95% (cụm tòa) | ΔMAE (SGD/tháng) | CI 95% ΔMAE | ΔR² so với toàn cục cùng dòng |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM | Dải giá dự đoán (ngưỡng phân vị) | 2 | 0,606 | 0,583 | -0,0237 | [-0,0308; -0,0167] | 38,4 | [28,7; 48,6] | -0,0167 |
| LightGBM | K-Means trên đặc trưng đầu vào | 2 | 0,606 | 0,595 | -0,0111 | [-0,0181; -0,0039] | 22,5 | [14,1; 32,2] | — |
| LightGBM | K-Means trên giá dự đoán | 2 | 0,606 | 0,591 | -0,0148 | [-0,0216; -0,0083] | 26,0 | [17,1; 35,1] | -0,0078 |
| LightGBM | Oracle: K-Means trên giá thật | 2 | 0,606 | 0,727 | 0,1207 | [0,1016; 0,1408] | -67,9 | [-78,0; -58,1] | — |
| LightGBM | Oracle: K-Means trên giá thật | 3 | 0,606 | 0,821 | 0,2150 | [0,1929; 0,2380] | -216,7 | [-236,3; -196,5] | — |
| LightGBM | Oracle: K-Means trên giá thật | 4 | 0,606 | 0,868 | 0,2617 | [0,2386; 0,2857] | -323,7 | [-347,4; -302,1] | — |
| LightGBM | Oracle: K-Means trên giá thật | 5 | 0,606 | 0,899 | 0,2929 | [0,2689; 0,3178] | -383,0 | [-410,6; -357,5] | — |
| Random Forest | Dải giá dự đoán (ngưỡng phân vị) | 2 | 0,594 | 0,593 | -0,0009 | [-0,0046; 0,0026] | 0,6 | [-4,1; 6,2] | 0,0009 |
| Random Forest | K-Means trên đặc trưng đầu vào | 4 | 0,594 | 0,593 | -0,0009 | [-0,0042; 0,0022] | 4,4 | [0,1; 8,6] | — |
| Random Forest | K-Means trên giá dự đoán | 3 | 0,594 | 0,590 | -0,0031 | [-0,0089; 0,0021] | 0,2 | [-8,6; 10,6] | -0,0013 |
| Random Forest | Oracle: K-Means trên giá thật | 2 | 0,594 | 0,723 | 0,1297 | [0,1110; 0,1497] | -75,5 | [-88,2; -61,7] | — |
| Random Forest | Oracle: K-Means trên giá thật | 3 | 0,594 | 0,822 | 0,2280 | [0,2067; 0,2508] | -232,0 | [-252,3; -212,7] | — |
| Random Forest | Oracle: K-Means trên giá thật | 4 | 0,594 | 0,870 | 0,2766 | [0,2541; 0,2998] | -334,8 | [-359,8; -311,1] | — |
| Random Forest | Oracle: K-Means trên giá thật | 5 | 0,594 | 0,903 | 0,3094 | [0,2866; 0,3331] | -406,8 | [-435,8; -379,6] | — |
