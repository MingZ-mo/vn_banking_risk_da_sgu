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
├── a-workSpace/                     # Tài liệu thiết kế, bối cảnh & Blueprint dự án
├── app.py                           # Ứng dụng Web App tương tác 4 Tabs (Streamlit + Plotly)
├── demo/                            # Trang Web Demo độc lập 100% offline (HTML/CSS/JS)
│   ├── index.html                   # Mở trực tiếp trên trình duyệt Chrome/Edge
│   ├── styles.css                   # Giao diện dashboard phân tích ngân hàng
│   ├── app.js                       # Biểu đồ SVG tương tác & tính trực tiếp OLS No-NVB + KTC 95%
│   └── data.js                      # Dữ liệu đồng bộ tự động bởi src/build_web_demo_data.py
├── da_for_dogs.md                   # Cẩm nang tự học DA & đồ án 7 ngày cho người mới bắt đầu
├── requirements.txt                 # Danh mục thư viện Python chuẩn (gồm streamlit & plotly)
├── README.md                        # Hướng dẫn cài đặt & vận hành hệ thống
├── data/
│   ├── raw/                         # Dữ liệu gốc Data.xlsx (13 sheets)
│   ├── interim/                     # Dữ liệu ghép nối trung gian (vn_banks_merged_raw.csv)
│   └── processed/                   # Dữ liệu đã làm sạch & biến đổi chuẩn KDD
│       ├── clean_data.csv           # 756 dòng sạch (27 NH x 28 Quý)
│       ├── vn_banks_transformed_unscaled.csv  # 729 dòng phân tập Train/Val/Test
│       ├── vn_banks_transformed_scaled.csv    # Dữ liệu đã chuẩn hóa StandardScaler
│       ├── vn_banks_clustered_results.csv     # Dữ liệu gán nhãn 4 Cụm & PCA 2D
│       └── vn_banks_test_predictions.csv      # Dự báo thực nghiệm tập Test (81 obs)
├── src/                             # Pipeline 10 script (step_00..09 theo lộ trình 8 bước KDD + QA) & build demo
│   ├── step_00_env_and_audit.py     # Bước 00: Khởi tạo môi trường & Kiểm toán 13 sheets
│   ├── step_01_merge_and_audit.py   # Bước 01: Hợp nhất bảng dữ liệu & Kiểm toán toán học
│   ├── step_02_eda_and_cleaning.py  # Bước 02: EDA, Thống kê mô tả & Xử lý ngoại lệ 3-Sigma
│   ├── step_03_transformation.py    # Bước 03: Biến đổi One-Hot, Rời rạc hóa & Chia tập thời gian
│   ├── step_04_ols_regression.py    # Bước 04: Hồi quy Đa biến OLS, Stepwise & Machine Learning
│   ├── step_05_assumptions_test.py  # Bước 05: Kiểm định 4 Giả định Thống kê OLS & Khắc phục HC3
│   ├── step_06_timeseries_ar.py     # Bước 06: Kiểm định dừng, ACF/PACF, Panel AR(1) & ARIMA
│   ├── step_07_clustering_models.py # Bước 07: Gom cụm K-Means, Ward Hierarchical & DBSCAN
│   ├── step_08_evaluation_final.py  # Bước 08: Đánh giá tổng hợp & Mô phỏng Stress Testing thuần vĩ mô
│   ├── step_09_final_qa_audit.py    # Bước 09: Kiểm toán chất lượng độc lập & Barem chấm điểm (QA Audit)
│   └── build_web_demo_data.py       # Đồng bộ dữ liệu thực nghiệm & ma trận hiệp phương sai ra demo/data.js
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
    ├── step_08_evaluation_report.md
    ├── step_09_final_qa_audit_report.md
    └── figures/                     # 19 Biểu đồ chuẩn xuất bản 300 DPI (fig_00 đến fig_15 + completeness)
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

### 2. Thực thi Pipeline chuẩn KDD - DA SGU (`step_00` đến `step_09`)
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

# Bước 09: Kiểm toán chất lượng độc lập (QA Audit) & Xuất báo cáo nghiệm thu
python src/step_09_final_qa_audit.py

# (Tùy chọn) Đồng bộ lại dữ liệu thực nghiệm cho trang Web Demo độc lập
python src/build_web_demo_data.py
```

### 3. Khởi chạy Ứng dụng Demo Tương tác (2 Phiên bản Đồng bộ)
Đáp ứng trọn vẹn 20% điểm số "Sản phẩm và Ứng dụng thực tế" theo Rubric giảng viên với **4 Tabs tương tác** (KPI & Combo/Radar, Phân cụm PCA 2D, Stress Testing 1Q/4Q đồng bộ kịch bản, và Đánh giá Mô hình tập Test 81 vs 78 obs + HC3):

1. **Phiên bản Web App Streamlit (Python):**
   ```bash
   streamlit run app.py
   ```
   Ứng dụng mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

2. **Phiên bản Trang Web Demo Độc lập (Offline HTML/CSS/JS):**
   - Mở trực tiếp file `demo/index.html` bằng Chrome/Edge — chạy 100% offline không cần cài Python hay máy chủ (tự dùng font hệ thống khi không có mạng), nhúng đầy đủ dữ liệu sạch & ma trận hiệp phương sai `OLS No-NVB` để tính trực tiếp Stress Testing 1Q [KTC 95%] & 4Q trên trình duyệt.

---

## 💡 TỔNG HỢP CÁC KẾT QUẢ ĐỊNH LƯỢNG CỐT LÕI

### 1. Phân cụm Sức khỏe Ngân hàng (K-Means & PCA 2D, Cấu hình $k = 4$)
- **Cụm 0 - Trụ cột Quy mô Khổng lồ (Big 4 & SHB - 4 NH):** Tổng tài sản trung bình **1,313,929 Tỷ VNĐ**, CIR thấp nhất ngành (**32.57%**), NPL thấp nhất (**1.60%**), và **quán tính nợ xấu cực thấp** ($\rho = 0.41$) nhờ năng lực trích lập và chủ động xóa nợ nội bảng (write-off) dứt điểm ngay trong quý.
- **Cụm 2 - Tư nhân Bán lẻ Năng động & Sinh lời cao (10 NH):** Tỷ suất sinh lời cao nhất hệ thống (**ROA = 2.16%**, **ROE = 22.09%**), đệm vốn an toàn dày (**CAR = 10.31%**), nhưng **quán tính nợ xấu rất cao** ($\rho = 0.84$) do danh mục cho vay tiêu dùng, thẻ và BĐS nhỏ lẻ cần nhiều quý để thu hồi.
- **Cụm 1 - NHTM Quy mô Nhỏ & Trung bình (12 NH):** Quy mô khiêm tốn (**139,596 Tỷ VNĐ**), chi phí vận hành đè nặng (**CIR = 54.24%**), sinh lời khiêm tốn (**ROA = 0.84%**).
- **Cụm 3 - Ngân hàng Tái cơ cấu (Ngoại lệ NVB - 1 NH):** Nợ xấu trung bình **10.72%**, quán tính nợ bùng nổ ($\rho = 1.12 > 1.0$), được DBSCAN tự động cô lập thành điểm dị biệt (Noise/Outlier).

### 2. So sánh Năng lực Dự báo trên Tập Test Độc lập (2024Q2 - 2024Q4)
| Hạng (81 obs) | Mô hình Dự báo | $R^2$ (81 obs) | MAE (81 obs) | RMSE (81 obs) | $R^2$ (78 obs, No NVB) | MAE (78 obs, No NVB) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **#1** | **Hồi quy Đa biến OLS (26 NH - loại NVB)** | **0.9411** | **0.4365%** | **0.9564%** | 0.8249 | 0.3194% |
| **#2** | **Panel AR(1) Loại trừ NVB (26 NH)** | **0.9341** | **0.4303%** | **1.0117%** | **0.8402** | 0.2960% |
| **#3** | **Random Forest Regressor** | **0.8826** | **0.4998%** | **1.3504%** | **0.8414** | 0.2966% |
| **#4** | **Naive Baseline ($y_{t+1} = y_t$)** | **0.8508** | **0.5407%** | **1.5222%** | **0.8398** | **0.2885%** |
| #5 | **Hồi quy Đa biến OLS (27 NH - có NVB)** | 0.7579 | 0.6764% | 1.9392% | 0.7677 | 0.3444% |

*(Trên OLS Loại trừ NVB + HC3, 3 yếu tố cảnh báo sớm ngoài `NPL_t` có ý nghĩa thống kê chặt ở $p_{\text{HC3}} < 0.02$: **`TUI`** $p=0.00036$, **`CPI`** $p=0.00745$, và **`Credit_Growth` QoQ** $p=0.01398$.)*

### 3. Kiểm định Sức chịu đựng Thuần Vĩ mô (Stress Testing — OLS No-NVB, không nhân tay NPL)
- **Kịch bản Cơ sở (Baseline - GDP 6.5%, CPI 103.5, TUI 35, Credit Growth 3.5%/quý):** Nợ xấu 26 NH lành mạnh là **2.11%** ở quý `t+1` (95% CI: $[2.02\%, 2.20\%]$) và **2.26%** tích lũy sau 4 quý.
- **Kịch bản Căng thẳng (Adverse Stress - GDP 3.5%, CPI 105.5, TUI 85, Credit Growth 5.5%/quý):** Nợ xấu vọt lên **2.49%** ngay ở `t+1` ($+0.38\%$, 95% CI: $[2.33\%, 2.65\%]$) và tích lũy lên **3.48%** sau 4 quý, vượt ngưỡng trần an toàn $3.0\%$ của NHNN (Cụm Nhỏ/TB lên tới **3.66%**).
- **Kịch bản Phục hồi (Favorable - GDP 7.5%, CPI 102.0, TUI 15, Credit Growth 3.0%/quý):** Nợ xấu hạ nhiệt về **1.92%** ở `t+1` (95% CI: $[1.79\%, 2.06\%]$) và **1.65%** sau 4 quý.

---

## 👥 THÀNH VIÊN THỰC HIỆN ĐỒ ÁN
- Nhóm sinh viên thực hiện Đồ án Môn học Phân tích Dữ liệu (DA - SGU)
- Giáo trình tham chiếu: Giáo trình Phân tích Dữ liệu & Quantitative Banking Pipeline - SGU.
