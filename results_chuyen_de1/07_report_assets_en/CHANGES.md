# Thay đổi so với báo cáo Chuyên đề 1 cũ

Sinh ngày 27/10/2026. Số liệu mới chỉ lấy từ `results_chuyen_de1/`. Số trong báo cáo cũ
chưa truy được về một lần chạy cụ thể nên **không giữ lại**; nếu cần so sánh, ghi rõ là số của giao thức cũ.

| Hạng mục | Báo cáo / pipeline cũ | Chuyên đề 1 hiện tại |
|---|---|---|
| Mẫu | 61.984 dòng (hoặc tập ghép được), lẫn giá bán `New Sale` và thuê phòng; lọc quantile trên toàn bộ dữ liệu | 50,380 giao dịch thuê nguyên căn có ngày ≥ 2018; ngưỡng lọc giá học từ train, test báo cả toàn bộ |
| Ghép tin đăng | `match_data.py` chọn tin theo |psf·diện tích − giá thật| | Khóa `title` = tên tòa, không dùng giá; kiểm tra bất biến đạt; ghép cũ chỉ còn là đối chứng rò rỉ |
| Đặc trưng | Diện tích, số phòng, district, region, tenure lấy từ tin ghép theo giá | CEA-only; thêm cấu trúc tòa và mức giá chào theo `title` làm nhánh so sánh |
| Chia dữ liệu | Theo số dòng (một ngày có thể ở cả hai phía); fold chứa ngày 1925/NaT | Theo ngày nguyên; hold-out cuối chuỗi bị khóa; 5 fold rolling-origin |
| Target encoding | KFold xáo trộn hoặc dòng trước (kể cả cùng ngày); "NIL" là một dự án | Chỉ ngày trước hẳn; test theo batch từ train; "NIL" là thiếu |
| Phân khúc | K-Means trên log-giá thật | Gán cụm không cần giá thật (covariate, giá dự đoán, dải giá); oracle chỉ mô tả; K chọn trên CV |
| Chỉ số | R²/RMSE trên log | R² log và giá, MAE/RMSE SGD/tháng, smearing; CI ghép cặp bootstrap theo cụm tòa |
| Môi trường | `.venv310` (Python 3.10) | `.venv_cd1` (Python 3.12, scipy 1.18.1; sklearn/pandas/numpy giữ nguyên) vì `.venv310` hỏng SciPy trên macOS 27 |
