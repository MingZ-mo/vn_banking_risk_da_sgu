# ĐỒ ÁN PHÂN TÍCH DỮ LIỆU TÀI CHÍNH NGÂN HÀNG (DA - SGU)

**ĐỀ TÀI:**  
**"Đánh giá Hiệu quả Tài chính (Gom cụm) và Dự báo Rủi ro Nợ xấu (Hồi quy & Chuỗi thời gian) của các Ngân hàng Thương mại Việt Nam"**

- **Học phần:** Phân tích Dữ liệu (Data Analysis - DA)
- **Đơn vị đào tạo:** Trường Đại học Sài Gòn (SGU)
- **Đối tượng nghiên cứu:** 27 Ngân hàng Thương mại (NHTM) Việt Nam niêm yết và đại chúng
- **Phạm vi thời gian:** 28 Quý liên tục từ **2018Q1 đến 2024Q4** (837 quan sát gốc, 756 quan sát sau làm sạch)
- **Dữ liệu nguồn:** `data/raw/Data.xlsx` (Kiểm toán trọn vẹn 13 sheets: `Data`, `Sheet1`, `Sheet2`, `TTS`, `Du no`, `HDV`, `CASA`, `NPL`, `ROA`, `ROE`, `VCSH`, `FTU`, `Macro`)

---

## 🏛️ CẤU TRÚC THƯ MỤC DỰ ÁN

```text
vn_banking_risk_da_sgu/
├── a-workSpace/                     # Tài liệu thiết kế & Blueprint dự án
├── app.py                           # Ứng dụng Web App tương tác (Streamlit Dashboard & Predictor)
├── requirements.txt                 # Danh mục thư viện Python chuẩn
├── README.md                        # Hướng dẫn cài đặt & vận hành hệ thống
├── data/
│   ├── raw/                         # Dữ liệu gốc Data.xlsx (13 sheets)
│   ├── interim/                     # Dữ liệu ghép nối trung gian (vn_banks_merged_raw.csv)
│   └── processed/                   # Dữ liệu đã làm sạch & biến đổi chuẩn KDD
│       ├── clean_data.csv           # 756 dòng sạch (27 NH x 28 Quý)
│       ├── vn_banks_transformed_unscaled.csv  # 729 dòng phân tập Train/Val/Test
│       ├── vn_banks_transformed_scaled.csv    # Dữ liệu đã chuẩn hóa StandardScaler
│       └── vn_banks_clustered_results.csv     # Dữ liệu gán nhãn 4 Cụm & PCA 2D
├── src/                             # Pipeline 8 bước thực thi tự động (Zero Hallucination)
│   ├── step_00_env_and_audit.py     # Bước 00: Khởi tạo môi trường & Kiểm toán 13 sheets
│   ├── step_01_merge_and_audit.py   # Bước 01: Hợp nhất bảng dữ liệu & Kiểm toán toán học
│   ├── step_02_eda_and_cleaning.py  # Bước 02: EDA, Thống kê mô tả & Xử lý ngoại lệ 3-Sigma
│   ├── step_03_transformation.py    # Bước 03: Biến đổi One-Hot, Rời rạc hóa & Chia tập thời gian
│   ├── step_04_ols_regression.py    # Bước 04: Hồi quy Đa biến OLS, Stepwise & Machine Learning
│   ├── step_05_assumptions_test.py  # Bước 05: Kiểm định 4 Giả định Thống kê OLS & Khắc phục
│   ├── step_06_timeseries_ar.py     # Bước 06: Kiểm định dừng, ACF/PACF, Panel AR(1) & ARIMA
│   ├── step_07_clustering_models.py # Bước 07: Gom cụm K-Means, Ward Hierarchical & DBSCAN
│   └── step_08_evaluation_final.py  # Bước 08: Đánh giá tổng hợp & Mô phỏng Stress Testing
└── reports/                         # Báo cáo học thuật chi tiết từng bước & Quyển báo cáo 5 Chương
    ├── FINAL_PROJECT_REPORT_DA_SGU.md # Quyển Báo cáo Đồ án Tổng kết Toàn diện (5 Chương chuẩn DA-SGU)
    ├── step_00_setup_report.md
    ├── step_01_data_audit_report.md
    ├── step_02_eda_cleaning_report.md
    ├── step_03_transformation_report.md
    ├── step_04_ols_modeling_report.md
    ├── step_05_assumptions_report.md
    ├── step_06_timeseries_ar_report.md
    ├── step_07_clustering_report.md
    └── figures/                     # 15 Biểu đồ chuẩn xuất bản 300 DPI (fig_01 đến fig_15)
```

---

## 🚀 HƯỚNG DẪN CÀI ĐẶT & CHẠY DỰ ÁN

### 1. Cài đặt Môi trường Python
Khuyến nghị sử dụng Python 3.10 hoặc 3.11:

```bash
# Di chuyển vào thư mục dự án
cd d:\A_Project\vn_banking_risk_da_sgu

# Cài đặt toàn bộ thư viện phụ thuộc
pip install -r requirements.txt
```

### 2. Thực thi Pipeline 8 bước theo đúng chuẩn KDD - DA SGU
Các script được thiết kế độc lập, có cơ chế tự kiểm thử (Self-test) và xuất báo cáo tự động:

```bash
# Bước 00: Kiểm toán cấu trúc 13 sheets trong file Data.xlsx
python src/step_00_env_and_audit.py

# Bước 01: Hợp nhất bảng dữ liệu & đối chiếu toán học Sheet1
python src/step_01_merge_and_audit.py

# Bước 02: Phân tích EDA, xử lý 19 ô NPL=0 và Outlier 3-sigma (NVB, VPB)
python src/step_02_eda_and_cleaning.py

# Bước 03: Biến đổi dữ liệu, phân tích tương quan & chia Train/Val/Test theo thời gian
python src/step_03_transformation.py

# Bước 04: Huấn luyện OLS Full, Stepwise, Ridge, Lasso, Random Forest
python src/step_04_ols_regression.py

# Bước 05: Kiểm định 4 Giả định OLS (Tuyến tính, Chuẩn, Đa cộng tuyến VIF, Phương sai sai số)
python src/step_05_assumptions_test.py

# Bước 06: Chuỗi thời gian (ADF, KPSS, ACF/PACF, Panel AR1, 27 mô hình cá thể, ARIMA)
python src/step_06_timeseries_ar.py

# Bước 07: Gom cụm phân loại sức khỏe ngân hàng (K-Means, Ward Hierarchical, DBSCAN, PCA 2D)
python src/step_07_clustering_models.py

# Bước 08: Đánh giá tổng hợp toàn diện & Mô phỏng Stress Testing kịch bản vĩ mô
python src/step_08_evaluation_final.py
```

### 3. Khởi chạy Ứng dụng Web App Tương tác (Streamlit)
Ứng dụng đáp ứng 20% điểm số "Sản phẩm và Ứng dụng thực tế" theo Rubric giảng viên:

```bash
streamlit run app.py
```
Ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

---

## 💡 TỔNG HỢP CÁC KẾT QUẢ ĐỊNH LƯỢNG CỐT LÕI

### 1. Phân cụm Sức khỏe Ngân hàng (K-Means & PCA 2D, Cấu hình $k = 4$)
- **Cụm 0 - Trụ cột Quy mô Khổng lồ (Big 4 & SHB - 4 NH):** Tổng tài sản trung bình **1,313,929 Tỷ VNĐ**, CIR thấp nhất ngành (**32.57%**), NPL thấp nhất (**1.60%**), và **quán tính nợ xấu cực thấp** ($\rho = 0.41$) nhờ năng lực trích lập và chủ động xóa nợ nội bảng (write-off) dứt điểm ngay trong quý.
- **Cụm 2 - Tư nhân Bán lẻ Năng động & Sinh lời cao (10 NH):** Tỷ suất sinh lời cao nhất hệ thống (**ROA = 2.16%**, **ROE = 22.09%**), đệm vốn an toàn dày (**CAR = 10.31%**), nhưng **quán tính nợ xấu rất cao** ($\rho = 0.84$) do danh mục cho vay tiêu dùng, thẻ và BĐS nhỏ lẻ cần nhiều quý để thu hồi.
- **Cụm 1 - NHTM Quy mô Nhỏ & Trung bình (12 NH):** Quy mô khiêm tốn (**139,596 Tỷ VNĐ**), chi phí vận hành đè nặng (**CIR = 54.24%**), sinh lời khiêm tốn (**ROA = 0.84%**).
- **Cụm 3 - Ngân hàng Tái cơ cấu (Ngoại lệ NVB - 1 NH):** Nợ xấu trung bình **10.72%**, quán tính nợ bùng nổ ($\rho = 1.12 > 1.0$), được DBSCAN tự động cô lập thành điểm dị biệt (Noise/Outlier).

### 2. So sánh Năng lực Dự báo trên Tập Test Độc lập (2024Q2 - 2024Q4, 81 quan sát)
| Thứ hạng | Mô hình Dự báo | $R^2$ Test Set | MAE (%) | RMSE (%) | MAPE (%) | Đánh giá |
|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **#1** | **Panel AR(1) Loại trừ NVB** | **0.9341** | **0.4303%** | **1.0117%** | **14.54%** | **Vô địch**: Tối ưu gom mẫu triệt tiêu phương sai |
| #2 | **Random Forest Regressor** | **0.8826** | **0.4998%** | **1.3504%** | **15.50%** | Nắm bắt tốt tương tác phi tuyến |
| #3 | **Naive Baseline ($y_{t+1} = y_t$)** | **0.8508** | **0.5407%** | **1.5222%** | **14.43%** | Chuẩn cơ sở rất mạnh trong tài chính |
| #4 | **Hồi quy Đa biến OLS Tối ưu** | **0.7579** | **0.6764%** | **1.9392%** | **18.42%** | Đã khắc phục đa cộng tuyến (VIF < 3.3) |

### 3. Kiểm định Sức chịu đựng Rủi ro Nợ xấu (Stress Testing)
- **Kịch bản Cơ sở (Baseline - GDP 6.5%, CPI 103.5):** Tỷ lệ nợ xấu dự báo toàn ngành là **2.72%** (95% CI: $[2.52\%, 2.92\%]$).
- **Kịch bản Căng thẳng (Adverse Stress - GDP 3.5%, CPI 104.5, TUI 75):** Tỷ lệ nợ xấu vọt lên **3.35%** (95% CI: $[3.16\%, 3.53\%]$), vượt ngưỡng trần an toàn $3.0\%$ của NHNN!
- **Kịch bản Phục hồi (Favorable - GDP 7.5%, CPI 102.5, CAR +2%):** Nợ xấu hạ nhiệt về **2.31%** (95% CI: $[2.06\%, 2.56\%]$).

---

## 👥 THÀNH VIÊN THỰC HIỆN ĐỒ ÁN
- Nhóm sinh viên thực hiện Đồ án Môn học Phân tích Dữ liệu (DA - SGU)
- Giáo trình tham chiếu: Giáo trình Phân tích Dữ liệu & Quantitative Banking Pipeline - SGU.
