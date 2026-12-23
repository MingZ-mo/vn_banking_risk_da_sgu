# BÁO CÁO TỔNG KẾT ĐỒ ÁN MÔN HỌC PHÂN TÍCH DỮ LIỆU (DA - SGU)

**ĐỀ TÀI:**  
# ĐÁNH GIÁ HIỆU QUẢ TÀI CHÍNH (GOM CỤM) VÀ DỰ BÁO RỦI RO NỢ XẤU (HỒI QUY & CHUỖI THỜI GIAN) CỦA CÁC NGÂN HÀNG THƯƠNG MẠI VIỆT NAM

---

- **Học phần:** Phân tích Dữ liệu (Data Analysis - DA)
- **Đơn vị đào tạo:** Khoa Công nghệ Thông tin / Toán - Ứng dụng, Trường Đại học Sài Gòn (SGU)
- **Nhóm sinh viên thực hiện:** Nhóm 02 sinh viên nghiên cứu định lượng tài chính ngân hàng
- **Dữ liệu thực nghiệm:** Dữ liệu tài chính & vĩ mô 27 Ngân hàng Thương mại Việt Nam giai đoạn 2018Q1 – 2024Q4 (nguồn `Data.xlsx`)
- **Bộ mã nguồn & sản phẩm dự án:** Thư mục `src/` (`step_00` đến `step_09` + `build_web_demo_data.py`), ứng dụng Web App `app.py` (Streamlit 4 Tabs) và trang Web Demo độc lập `demo/index.html` (chạy 100% offline trên trình duyệt)

---

## MỤC LỤC TỔNG THỂ

- [CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI, BỐI CẢNH VÀ CÂU HỎI NGHIÊN CỨU](#chương-1-giới-thiệu-đề-tài-bối-cảnh-và-câu-hỏi-nghiên-cứu)
- [CHƯƠNG 2: CƠ SỞ LÝ THUYẾT & PHƯƠNG PHÁP LUẬN KDD - DA SGU](#chương-2-cơ-sở-lý-thuyết--phương-pháp-luận-kdd---da-sgu)
- [CHƯƠNG 3: KIỂM TOÁN DỮ LIỆU, EDA, LÀM SẠCH VÀ BIẾN ĐỔI CHỐNG RÒ RỈ](#chương-3-kiểm-toán-dữ-liệu-eda-làm-sạch-và-biến-đổi-chống-rò-rỉ)
- [CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM GOM CỤM, HỒI QUY ĐA BIẾN VÀ CHUỖI THỜI GIAN](#chương-4-kết-quả-thực-nghiệm-gom-cụm-hồi-quy-đa-biến-và-chuỗi-thời-gian)
- [CHƯƠNG 5: TỔNG HỢP INSIGHT, STRESS TESTING, WEB APP VÀ KHUYẾN NGHỊ](#chương-5-tổng-hợp-insight-stress-testing-web-app-và-khuyến-nghị)

---

## CHƯƠNG 1: GIỚI THIỆU ĐỀ TÀI, BỐI CẢNH VÀ CÂU HỎI NGHIÊN CỨU

### 1.1. Bối cảnh Ngành Ngân hàng Thương mại Việt Nam (2018 – 2024)
Hệ thống Ngân hàng Thương mại (NHTM) giữ vai trò huyết mạch của nền kinh tế Việt Nam, cung ứng trên $80\%$ nguồn vốn tín dụng cho sản xuất, kinh doanh và tiêu dùng. Giai đoạn 2018 – 2024 chứng kiến những bước ngoặt lịch sử:
1. **Giai đoạn Trước COVID-19 (2018Q1 – 2019Q4):** Tăng trưởng kinh tế vĩ mô ổn định ($GDP \approx 7.09\% - 7.80\%$, trung bình $7.41\%$), tỷ lệ nợ xấu nội bảng toàn ngành được kiểm soát tốt quanh mức $1.97\%$, lợi nhuận các ngân hàng tăng trưởng cao nhờ biên lãi thuần (NIM) mở rộng và chuyển dịch sang mảng bán lẻ.
2. **Giai đoạn Dịch bệnh COVID-19 (2020Q1 – 2021Q4):** Các đợt giãn cách xã hội gây gián đoạn chuỗi cung ứng. Ngân hàng Nhà nước (NHNN) ban hành các Thông tư (như Thông tư 01/2020/TT-NHNN, Thông tư 14/2021/TT-NHNN) cho phép cơ cấu lại thời hạn trả nợ, miễn giảm lãi và **giữ nguyên nhóm nợ**. Nhờ đó, tỷ lệ nợ xấu báo cáo vẫn duy trì ở mức thấp ($1.89\%$), nhưng áp lực rủi ro tín dụng tiềm ẩn bắt đầu tích tụ.
3. **Giai đoạn Hậu COVID & Suy thoái Bất động sản (2022Q1 – 2024Q4):** Khi các chính sách hoãn phân loại nợ hết hiệu lực, kết hợp với các biến cố thanh khoản trên thị trường trái phiếu doanh nghiệp và sự đóng băng của thị trường bất động sản, tỷ lệ nợ xấu thực tế nhảy vọt lên mức trung bình **$2.95\%$**, thậm chí có những ngân hàng tái cơ cấu ghi nhận nợ xấu vượt trên $10\%$ đến $35\%$.

![Xu hướng Sinh lời và Nợ xấu Toàn ngành 2018–2024](figures/fig_01_combo_chart_industry_trend.png)

### 1.2. Mục tiêu Nghiên cứu của Đồ án
Đồ án hướng tới giải quyết trọn vẹn 2 mục tiêu lớn theo đúng chuẩn giáo trình Phân tích Dữ liệu (DA - SGU):
- **Mục tiêu 1 (Gom cụm không giám sát - Unsupervised Clustering):** Đánh giá sức khỏe tài chính và phân loại tự động 27 NHTM Việt Nam dựa trên đa chiều chỉ số (`SIZE`, `ROA`, `ROE`, `CAR`, `LDR`, `CIR`, `NPL` và hệ số quán tính động học $\rho_{\text{NPL}}$). Làm rõ sự phân hóa giữa các trường phái quản trị ngân hàng (Trụ cột Nhà nước Big 4 vs. Tư nhân Bán lẻ Năng động vs. NHTM Nhỏ vs. Ngân hàng Tái cơ cấu).
- **Mục tiêu 2 (Dự báo có giám sát & Chuỗi thời gian - Supervised Regression & Time-Series):** Xây dựng mô hình hồi quy đa biến và chuỗi thời gian tự hồi quy nhằm dự báo tỷ lệ nợ xấu quý tiếp theo ($NPL_{t+1}$), kiểm định tính vững chắc của 4 giả định OLS, đánh giá vai trò của các yếu tố nội tại và vĩ mô, đồng thời thực hiện kiểm định sức chịu đựng rủi ro (Stress Testing).

### 1.3. Các Câu hỏi Nghiên cứu Cốt lõi
1. **Về gom cụm:** Cấu trúc phân cụm tối ưu của hệ thống ngân hàng Việt Nam là $k = 3$ hay $k = 4$? Những chỉ số tài chính nào đóng vai trò phân hóa mạnh nhất trên không gian 2D PCA?
2. **Về quán tính nợ xấu:** Nợ xấu ngân hàng có tính tự hồi quy (quán tính $\rho$) cao đến mức nào? Tại sao khối Big 4 có $\rho$ thấp trong khi khối Bán lẻ tư nhân lại có $\rho$ bám dai dẳng?
3. **Về mô hình dự báo:** Mô hình kinh tế lượng OLS có vượt qua được chuẩn cơ sở Naive Baseline ($y_{t+1} = y_t$) không? Các thuật toán Machine Learning (Random Forest) và Panel AR(1) thể hiện ưu thế gì?
4. **Về phản ứng vĩ mô:** Khi nền kinh tế đối mặt với cú sốc tăng trưởng chậm lại (`GDP = 3.5%`), lạm phát tăng (`CPI = 105.5`), bất định tin tức tăng cao (`TUI = 85`) và tăng trưởng tín dụng quý `5.5%/quý`, tỷ lệ nợ xấu toàn ngành và từng cụm ngân hàng sẽ biến động ra sao sau 1 quý (`t+1`) và tích lũy sau 4 quý (`t+4`)?

---

## CHƯƠNG 2: CƠ SỞ LÝ THUYẾT & PHƯƠNG PHÁP LUẬN KDD - DA SGU

### 2.1. Quy trình Khám phá Tri thức từ Dữ liệu (KDD Process) & Pipeline 8 bước
Đồ án tuân thủ nghiêm ngặt quy trình KDD chuẩn mực gồm 5 giai đoạn: Lựa chọn (Selection) $\rightarrow$ Tiền xử lý (Preprocessing) $\rightarrow$ Biến đổi (Transformation) $\rightarrow$ Khai phá dữ liệu (Data Mining / Modeling) $\rightarrow$ Đánh giá & Diễn giải (Evaluation & Interpretation), được cụ thể hóa thành Pipeline 8 bước của giảng viên:
- **Bước 00 & 01:** Kiểm toán môi trường, quét 13 sheets trong `Data.xlsx`, hợp nhất bảng dữ liệu và kiểm toán toán học.
- **Bước 02:** Khám phá dữ liệu (EDA), phân tích xu hướng và xử lý ngoại lệ theo quy tắc $3\sigma$ $(\mu \pm 3\sigma)$.
- **Bước 03:** Biến đổi dữ liệu (Mã hóa One-Hot, Rời rạc hóa) và chia tập dữ liệu theo thời gian (Time-based Split) chống rò rỉ tương lai (Data Leakage).
- **Bước 04:** Huấn luyện mô hình Hồi quy Đa biến OLS, Stepwise Selection và các mô hình học máy (Ridge, Lasso, Random Forest).
- **Bước 05:** Kiểm định 4 Giả định Thống kê Bắt buộc của OLS (Tuyến tính, Phân phối chuẩn, Đa cộng tuyến VIF, Phương sai sai số đồng nhất).
- **Bước 06:** Phân tích Chuỗi thời gian (Kiểm định dừng kép ADF & KPSS, ACF/PACF, Panel AR(1), 27 mô hình AR(1) cá thể và ARIMA).
- **Bước 07:** Khai phá Gom cụm (K-Means, Ward Hierarchical Clustering, DBSCAN, Giảm chiều PCA 2D và Convex Hull).
- **Bước 08 & 09:** Đánh giá tổng hợp các chỉ số toán học, Mô phỏng Stress Testing kịch bản vĩ mô, kiểm toán chất lượng tự động (`step_09_final_qa_audit.py`), đóng gói ứng dụng Web App Streamlit 4 Tabs (`app.py`) và trang Web Demo độc lập (`demo/index.html` đồng bộ qua `src/build_web_demo_data.py`).

![Kiến trúc Quy trình KDD và Pipeline Dự án](figures/fig_00_kdd_pipeline_architecture.png)

### 2.2. Cơ sở Toán học của các Thuật toán & Mô hình
1. **Mô hình Hồi quy Tuyến tính Cổ điển (OLS Regression):**
   $$Y_{i, t+1} = \beta_0 + \sum_{k=1}^K \beta_k X_{k, i, t} + \epsilon_{i, t}$$
   Trong đó, hệ số $\beta$ được ước lượng bằng phương pháp bình phương bé nhất tối thiểu hóa $\sum e_i^2$.
2. **Thuật toán Gom cụm K-Means:**
   Tối thiểu hóa hàm mục tiêu WCSS (Within-Cluster Sum of Squares / Inertia):
   $$J = \sum_{j=1}^k \sum_{x_i \in C_j} ||x_i - \mu_j||^2$$
   Số cụm tối ưu được xác định qua Điểm uốn Elbow, Hệ số Silhouette ($S_i \in [-1, 1]$) và Chỉ số Davies-Bouldin ($DB$, càng nhỏ càng tách bạch).
3. **Mô hình Tự hồi quy Chuỗi thời gian AR(1):**
   $$Y_t = c + \rho Y_{t-1} + \epsilon_t$$
   Điều kiện dừng yếu: $|\rho| < 1$. Hệ số $\rho$ đo lường quán tính rủi ro (Persistence / Inertia).
4. **Phân tích Thành phần Chính (PCA):**
   Tìm kiếm các vector trực giao cực đại hóa phương sai chiếu, giúp giảm từ không gian 8 chiều xuống mặt phẳng 2D ($PC1, PC2$) mà vẫn giữ lại phần lớn thông tin cấu trúc dữ liệu.

---

## CHƯƠNG 3: KIỂM TOÁN DỮ LIỆU, EDA, LÀM SẠCH VÀ BIẾN ĐỔI CHỐNG RÒ RỈ

### 3.1. Kiểm toán Cấu trúc 13 Sheets trong File `Data.xlsx`
Quá trình kiểm toán phát hiện file `Data.xlsx` gồm 13 sheets:
- Sheet `Data` chứa 756 dòng (27 ngân hàng $\times$ 28 quý, từ 2018Q1 đến 2024Q4).
- Sheet `Sheet2` chứa 81 dòng dữ liệu bổ sung của năm 2025 (2025Q1 – 2025Q3) nhưng bị mất tiêu đề dòng 1. Nhóm đã phục hồi thành công tiêu đề và quyết định lưu giữ thành 2 tập dữ liệu: Tập phân tích chuẩn (2018–2024) và Tập mở rộng 2025.
- Sheet `Sheet1` chứa các giá trị tuyệt đối (`Size`, `Equity`, `Du no`, `HDV`). Nhóm đã thực hiện kiểm toán toán học và chứng minh tính nhất quán hoàn hảo:
  + $\ln(\text{Size}) == \text{SIZE}$ với sai số tối đa $4.99 \times 10^{-9}$.
  + $\text{Equity} / \text{Size} == \text{CAR}$.
  + $\text{Du no} / \text{HDV} == \text{LDR}$.

### 3.2. Làm sạch Dữ liệu & Xử lý Ngoại lệ (EDA & Cleaning)
1. **Khử trùng lặp:** Xác nhận đủ 837 quan sát duy nhất theo cặp khóa `(Bank, Time)`.
2. **Xử lý 19 ô nợ xấu bị điền bằng 0 (`NPL == 0.0`):** Do nợ xấu ngân hàng thương mại không thể bằng 0 tuyệt đối (lỗi nhập liệu Excel), nhóm áp dụng phương pháp điền tiến theo thời gian (`ffill()`) kết hợp giá trị trung vị của nhóm đồng quy mô năm 2018Q1 (tránh tuyệt đối `bfill` để ngăn Data Leakage).
3. **Phát hiện Ngoại lệ theo Quy tắc 3-Sigma ($\mu \pm 3\sigma$):**
   - Tỷ lệ nợ xấu của `NVB` đạt đỉnh $35.3\%$ vào `2024Q2` (vượt xa ngưỡng $\mu + 3\sigma = 11.17\%$).
   - Tỷ suất sinh lời `ROA` của `VPB` đạt $6.4\%$ vào `2022Q1` (vượt ngưỡng $\mu + 3\sigma = 4.05\%$) do ghi nhận lợi nhuận đột biến từ thương vụ thoái vốn $49\%$ FE Credit cho đối tác Nhật Bản SMBC.
   - Nhóm quyết định lưu trữ song song 2 phiên bản: `vn_banks_cleaned_3sigma_strict.csv` (thay thế ngoại lệ theo 3-Sigma) và `clean_data.csv` (bảo tồn giá trị thực tế có kiểm soát, chỉ Winsorize 1%–99% dị biệt `CIR = -2.304` của `NVB` ở `2024Q4`).

![Hiện trạng Độ đầy đủ Dữ liệu trước Làm sạch](figures/step_01_data_completeness.png)
![Phân phối Dữ liệu Trước Làm sạch](figures/fig_02_boxplots_before_cleaning.png)
![Phân phối Dữ liệu Sau Làm sạch](figures/fig_03_boxplots_after_cleaning.png)

### 3.3. Biến đổi Dữ liệu & Phân chia Tập dữ liệu theo Thời gian (Time-Based Split)
Để phản ánh đúng thực tế dự báo tương lai và chống rò rỉ dữ liệu (Strict Anti-Data Leakage), toàn bộ 729 quan sát có đủ biến trễ (`2018Q2` – `2024Q4`, bỏ 27 dòng `2018Q1` do thiếu `NPL_lag1`, còn nhãn đích `Target_NPL_next` của `2024Q4` đối chiếu thực tế sang `2025Q1` từ `Sheet2`) được phân chia theo trục thời gian tuyến tính (`shuffle=False`):
- **Tập Huấn luyện (Train Set):** 2018Q2 – 2023Q2 (21 quý, 567 quan sát, chiếm $77.8\%$).
- **Tập Hiệu chỉnh (Validation Set):** 2023Q3 – 2024Q1 (3 quý, 81 quan sát, chiếm $11.1\%$).
- **Tập Kiểm thử Độc lập (Test Set):** 2024Q2 – 2024Q4 (3 quý, 81 quan sát, chiếm $11.1\%$).

Toàn bộ các bộ chuẩn hóa `StandardScaler` được gọi lệnh `.fit()` duy nhất trên tập Train và áp dụng `.transform()` lên tập Validation và Test.

![Ma trận Tương quan Pearson](figures/fig_04_correlation_heatmap.png)
![Biểu đồ Phân tán các Biến độc lập với Target_NPL_next](figures/fig_05_scatter_plots_X_vs_Y.png)

---

## CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM GOM CỤM, HỒI QUY ĐA BIẾN VÀ CHUỖI THỜI GIAN

### 4.1. Thực nghiệm Gom cụm Sức khỏe Ngân hàng (HƯỚNG 1)
Áp dụng K-Means, Ward Hierarchical Clustering và DBSCAN trên không gian 8 biến chuẩn hóa:

#### 4.1.1. Khảo sát Số cụm Tối ưu $k$
- $k = 2$: Đạt Silhouette thô cao nhất ($0.2872$) nhưng chỉ phân đôi thô hệ thống, WCSS còn lớn ($141.25$).
- $k = 3$: Tối ưu **Davies-Bouldin Index trong nhóm $k$ nhỏ ($0.8851$)**, Silhouette = $0.2769$, WCSS giảm mạnh xuống $103.21$.
- $k = 4$: Đạt **Silhouette Score = $0.2793$** (cao hơn $k = 3$; theo chuẩn Kaufman & Rousseeuw ngưỡng $0.25 - 0.50$ phản ánh cấu trúc tách cụm ở mức trung bình–yếu do các ngân hàng Việt Nam chuyển dịch liên tục), WCSS giảm tiếp xuống $80.75$. Cấu hình $k = 4$ được chọn vì mang ý nghĩa nghiệp vụ rõ nét khi tách nhóm dẫn đầu thành: Cụm 0 gồm 3 Big 4 niêm yết (`VCB`, `BID`, `CTG` — không gồm Agribank) cùng `SHB`, và Cụm 2 gồm 10 NHTM Tư nhân Bán lẻ năng động. *(Lưu ý: 7 chỉ số tĩnh tính trung bình 2018–2024, biến động học `rho_NPL` ước lượng trên tập Train 2018Q2–2023Q2).*

![Khảo sát Số Cụm k Tối ưu](figures/fig_13_kmeans_elbow_silhouette.png)

#### 4.1.2. Hồ sơ Chi tiết 4 Cụm Ngân hàng (Cấu hình $k = 4$)
| Cụm | Tên Định danh Nghiệp vụ | Số NH | Tổng Tài sản TB | ROA TB | ROE TB | CAR TB | CIR TB | NPL TB | Quán tính $\rho$ | Thành viên Tiêu biểu |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Cụm 0** | **Trụ cột Quy mô Khổng lồ (Big 4 & SHB)** | 4 | **1,313,929 Tỷ** | 1.21% | 18.91% | 6.39% | **32.57%** | **1.60%** | **0.41** | `VCB`, `BID`, `CTG`, `SHB` |
| **Cụm 2** | **Tư nhân Bán lẻ Năng động & Sinh lời cao** | 10 | 375,697 Tỷ | **2.16%** | **22.09%** | **10.31%** | 38.09% | 1.99% | **0.84** | `TCB`, `MBB`, `ACB`, `VPB`, `VIB`... |
| **Cụm 1** | **NHTM Quy mô Nhỏ & Trung bình** | 12 | 139,596 Tỷ | 0.84% | 10.40% | 8.48% | 54.24% | 2.24% | 0.65 | `STB`, `SSB`, `EIB`, `NAB`, `BAB`... |
| **Cụm 3** | **Ngân hàng Tái cơ cấu (Ngoại lệ Anomaly)** | 1 | 82,303 Tỷ | **-0.18%** | **-3.29%** | 5.52% | 82.22% | **10.72%** | **1.12** | `NVB` |

![Mặt phẳng PCA 2D và Dendrogram](figures/fig_14_clustering_pca_and_dendrogram.png)

- **Điểm nhấn Nghiệp vụ:** Thuật toán **DBSCAN** ($\epsilon = 2.0$) đã tự động cô lập `NVB` thành điểm ngoại lệ rủi ro (Noise point), đồng thời phân lập `VPB`, `TCB` và `VCB` ở các biên cực trị của quy mô và hiệu quả kinh doanh.

---

### 4.2. Thực nghiệm Mô hình Hồi quy Đa biến & Kiểm định 4 Giả định OLS
Để đánh giá toàn diện tác động của ngoại lệ tái cơ cấu `NVB`, nghiên cứu ước lượng song song 2 phiên bản mô hình OLS tối ưu VIF (12 biến, sau khi loại `ROE`):
1. **OLS 27 Ngân hàng (Toàn bộ mẫu Train, 567 quan sát):** Hệ số trễ bị kéo lên $\beta_{\text{NPL}} = +1.0689 > 1$ (trạng thái bùng nổ) do cú sốc `NVB` (35.3%), và sau hiệu chỉnh HC3 **duy nhất `NPL` giữ ý nghĩa thống kê ở mức 5% ($p < 0.0001$)** — toàn bộ 11 biến nội tại & vĩ mô còn lại đều có $p_{\text{HC3}} > 0.05$ (`CAR` $0.065$, `LDR` $0.127$, `Post_COVID` $0.132$).
2. **OLS Loại trừ `NVB` (26 Ngân hàng lành mạnh, 546 quan sát — Mô hình chính cho diễn giải & Stress Testing):**
$$\begin{aligned}
\widehat{Target\_NPL}_{next} = &-0.0452 + 0.8601 \cdot NPL + 0.0325 \cdot ROA - 0.0090 \cdot CAR + 0.0034 \cdot LDR \\
&+ 0.0012 \cdot CIR - 0.0004 \cdot SIZE + 0.0111 \cdot Credit\_Growth - 0.0014 \cdot GDP \\
&+ 0.0005 \cdot CPI + 0.00004 \cdot TUI + 0.0002 \cdot COVID + 0.0005 \cdot Post\_COVID
\end{aligned}$$

#### Xếp hạng Yếu tố Liên hệ có Ý nghĩa Thống kê (OLS No-NVB + HC3, 26 NH lành mạnh)
1. **$NPL$ (Tỷ lệ nợ xấu hiện tại):** $\beta^* = +0.8635$ ($B = +0.8601$, $p_{\text{HC3}} < 0.0001$). Liên kết thuận chiều áp đảo tuyệt đối (dừng yếu $\rho < 1$).
2. **$TUI$ (Bất định truyền thông kinh tế):** $\beta^* = +0.0779$ ($B = +0.00004$, $p_{\text{HC3}} = 0.00036$). Tín hiệu cảnh báo sớm rõ nét nhất ngoài nợ xấu trễ: truyền thông kinh tế bất định tăng đi kèm rủi ro nợ xấu quý sau tăng.
3. **$CPI$ (Chỉ số giá tiêu dùng / Lạm phát):** $\beta^* = +0.0517$ ($B = +0.00047$, $p_{\text{HC3}} = 0.00745$). Áp lực lạm phát cao gắn liền với nợ xấu quý sau gia tăng.
4. **$Credit\_Growth$ (Tăng trưởng tín dụng theo quý QoQ):** $\beta^* = +0.0405$ ($B = +0.01113$, $p_{\text{HC3}} = 0.01398$). Mở rộng tín dụng nhanh theo quý đi kèm áp lực nợ xấu nhích lên ở kỳ kế tiếp.

*(Bổ sung: Khi chạy hồi quy cấu trúc bỏ `NPL_t` để giải thích **mức độ** nợ xấu giữa 26 NH lành mạnh, các đặc điểm gắn chặt nhất theo HC3 là `SIZE` nghịch biến $p < 0.0001$, `LDR` đồng biến $p = 0.00015$, `CPI` đồng biến $p = 0.0150$, và `ROA` nghịch biến $p = 0.0550$).*

#### Kết quả Kiểm định 4 Giả định OLS:
- **Giả định 1 (Tuyến tính - Linearity):** $F = 510.87$, $p = 2.39 \times 10^{-290} \rightarrow$ **ĐẠT**.
- **Giả định 2 (Phân phối chuẩn sai số - Residual Normality):** Phân phối có hiện tượng đuôi béo (Fat-tail) do ngoại lệ NVB ($W = 0.6365$). Áp dụng Định lý Giới hạn Trung tâm (CLT với $n=567 > 30$) và mô hình Log-linear ($W = 0.9415$) để đảm bảo tính vững của kiểm định $t$ và $F$.
- **Giả định 3 (Đa cộng tuyến - Multicollinearity):** Mô hình đầy đủ vi phạm do $\text{VIF}(ROA) = 14.20$, $\text{VIF}(ROE) = 10.69$ (cấu trúc $\text{ROE} = \text{ROA}/\text{CAR}$). Sau khi loại bỏ `ROE`, **toàn bộ 12 biến đều có $\text{VIF} \le 3.26$** (vượt xa ngưỡng an toàn $< 10$).
- **Giả định 4 (Phương sai sai số đồng nhất - Homoscedasticity):** Kiểm định Breusch-Pagan phát hiện phương sai thay đổi ($LM = 36.54, p = 2.65 \times 10^{-4}$). Khắc phục bằng **Sai số Chuẩn Mạnh HC3**: trên tập 27 NH chỉ `NPL` còn ý nghĩa (do `NVB` làm phình sai số chuẩn), và khi tách `NVB` (26 NH lành mạnh) thì `NPL`, `TUI`, `CPI`, `Credit_Growth` đều có ý nghĩa chặt ở $\alpha = 0.05$.

![Kiểm định Giả định 1 - Tuyến tính](figures/fig_07_assumption1_linearity.png)
![Kiểm định Giả định 2 - Phân phối chuẩn phần dư](figures/fig_08_assumption2_residual_normality.png)
![Kiểm định Giả định 3 - Đa cộng tuyến VIF](figures/fig_09_assumption3_vif_chart.png)
![Kiểm định Giả định 4 - Phương sai sai số đồng nhất](figures/fig_10_assumption4_homoscedasticity.png)

---

### 4.3. Mô hình Chuỗi Thời gian Tự hồi quy AR(1) & ARIMA (HƯỚNG 2)
1. **Kiểm định Tính dừng kép (ADF & KPSS):** Chuỗi nợ xấu trung vị ngành và ngân hàng lớn (`VCB`, `Industry Median`) có nghiệm đơn vị ở bậc gốc $I(0)$ và **dừng sai phân bậc 1 $I(1)$** ($p_{\text{ADF}} < 10^{-8}, p_{\text{KPSS}} \ge 0.10$).
2. **Nhận dạng Box-Jenkins qua ACF & PACF:** Hàm ACF suy giảm chậm (Tail-off) kết hợp PACF cắt cụt tại trễ 1 (Spike at lag 1) khẳng định cấu trúc **AR(1)** là quy luật động học nội tại chi phối nợ xấu ngân hàng.
3. **Mô hình Panel AR(1):**
   - Khi có `NVB`: $\rho = 1.0800 > 1.0$ (Bị méo bởi trạng thái tự hồi quy bùng nổ của ngân hàng tái cơ cấu).
   - Khi loại trừ `NVB`: **$\rho = 0.8793 < 1.0$**, $\beta_0 = 0.0026$, $R^2 = 0.7793$, $p < 10^{-180}$. Phản ánh đúng quán tính nợ xấu của 26 ngân hàng lành mạnh.
4. **Phân hóa Quán tính $\rho$ giữa 3 Khối Ngân hàng:**
   - **Khối Big 4 niêm yết (`VCB`, `BID`, `CTG` — không gồm Agribank):** $\rho_{\text{mean}} = 0.3591$ (`VCB` đạt $0.0898$ với $p = 0.699$, `CTG` đạt $0.2331$ với $p = 0.307$ trên mẫu nhỏ $T = 21$ quý do NPL dao động cực hẹp quanh mức sàn `0.6%–1.4%` và `0.9%–1.9%`, còn `BID` đạt $0.7545$). Giả thuyết nghiệp vụ phù hợp bối cảnh ngành (lưu ý `Data.xlsx` chưa có cột `LLR`) là năng lực trích lập dự phòng và xử lý nợ nội bảng mạnh giúp ổn định mặt bằng nợ xấu.
   - **Khối Bán lẻ Tư nhân:** $\rho_{\text{mean}} = 0.7847$ (`VIB` $0.9865$, `VPB` $0.9401$). Một phần do xu hướng tăng NPL rõ rệt giai đoạn 2021–2023, đồng thời gắn với đặc thù cho vay tiêu dùng, thẻ tín dụng, ô tô cần nhiều quý để thu hồi tài sản.
   - **Khối Ngân hàng Tái cơ cấu:** `NVB` có $\rho = 1.1212 > 1.0$ do nợ xấu tích tụ bộc phát trong đề án tái cơ cấu. *(Lưu ý: khi dự phóng ARIMA(2,0,1) cho `NVB` sang 2025Q4, ngoại suy tuyến tính thô giảm dưới 0 nên được chặn dưới theo ràng buộc không âm $\text{NPL} \ge 0.00\%$).*

![Biểu đồ ACF và PACF](figures/fig_11_acf_pacf_plots.png)
![Dự báo Chuỗi Thời gian AR1 và ARIMA](figures/fig_12_ar_arima_forecast.png)

---

### 4.4. Bảng So sánh Năng lực Dự báo Tổng hợp trên Tập Test Độc lập (2024Q2 – 2024Q4)

Để đảm bảo đánh giá khách quan (không bị 3 quan sát tái cơ cấu của `NVB` che khuất hiệu năng trên 26 ngân hàng bình thường), kết quả tập Test được báo cáo song song trên **Toàn bộ 81 quan sát** và **78 quan sát (26 NH lành mạnh, loại `NVB`)**:

| Hạng (81 obs) | Mô hình Dự báo | $R^2$ (81 obs) | MAE (81 obs) | RMSE (81 obs) | $R^2$ (78 obs, No NVB) | MAE (78 obs, No NVB) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **#1** | **Hồi quy Đa biến OLS (26 NH - loại NVB)** | **0.9411** | **0.4365%** | **0.9564%** | 0.8249 | 0.3194% |
| **#2** | **Panel AR(1) Loại trừ NVB (26 NH)** | **0.9341** | **0.4303%** | **1.0117%** | **0.8402** | 0.2960% |
| **#3** | **Random Forest Regressor** | **0.8826** | **0.4998%** | **1.3504%** | **0.8414** | 0.2966% |
| **#4** | **Naive Baseline ($y_{t+1} = y_t$)** | **0.8508** | **0.5407%** | **1.5222%** | **0.8398** | **0.2885%** |
| #5 | Hồi quy Lasso (L1 Penalty, 27 NH) | 0.7648 | 0.6711% | 1.9114% | 0.7701 | 0.3437% |
| #6 | Panel AR(1) Toàn bộ (27 NH) | 0.7628 | 0.6350% | 1.9193% | 0.8131 | 0.3027% |
| #7 | Hồi quy Ridge (L2 Penalty, 27 NH) | 0.7603 | 0.6743% | 1.9295% | 0.7681 | 0.3442% |
| #8 | Hồi quy Đa biến OLS (27 NH - có NVB) | 0.7579 | 0.6764% | 1.9392% | 0.7677 | 0.3444% |
| #9 | Mean Baseline | -0.0572 | 1.4881% | 4.0522% | -0.0593 | 0.8066% |

*(Ghi chú đồng bộ: Bảng tổng hợp Bước 08 này huấn luyện đồng nhất Ridge, Lasso và Random Forest trên bộ **12 biến sau loại `ROE`**, do đó `Random Forest` đạt $R^2 = 0.8826, \text{MAE} = 0.4998\%$, khác nhẹ so với bản 13 biến có `ROE` ở Bước 04 là $R^2 = 0.8804, \text{MAE} = 0.495\%$.)*

![So sánh Thực tế và Dự báo trên Tập Test](figures/fig_06_actual_vs_predicted.png)
![So sánh Hiệu năng các Mô hình Dự báo](figures/fig_08_model_comparison_metrics.png)

---

### 4.5. Phân tích Lỗi Dự báo Thực nghiệm trên Tập Test (Error Analysis)
Quá trình phân tích phần dư trên 81 quan sát thực tế của tập kiểm thử độc lập (2024Q2 – 2024Q4) chỉ ra rằng:
1. **Nguồn gốc sai số cực trị:** Hơn $60\%$ tổng sai số bình phương của toàn bộ tập Test bắt nguồn từ duy nhất ngân hàng tái cơ cấu `NVB` (sai số tuyệt đối lớn nhất đạt `0.0766` ở Panel AR1 No-NVB và `0.1354` ở OLS 27 NH vào 2024Q3). Điều này phản ánh thực tiễn `NVB` xử lý nợ đột biến qua VAMC khiến nợ xấu giảm dốc từ `35.3%` về `19.5%` (và `14.0%` ở 2025Q1). Các mô hình loại trừ `NVB` khi huấn luyện (`OLS No-NVB`, `Panel AR(1) No-NVB`) giữ được $\rho \approx 0.86 - 0.88 < 1$ nên vượt trội hoàn toàn OLS 27 NH ($\rho = 1.07 > 1$) trên toàn bộ 81 quan sát.
2. **Độ chính xác trung thực trên 26 ngân hàng lành mạnh (78 quan sát, loại `NVB`):** Khi tách riêng 26 ngân hàng bình thường, **Naive Baseline (`MAE = 0.2885%`, $R^2 = 0.8398$)**, **Panel AR(1) No-NVB (`MAE = 0.2960%`, $R^2 = 0.8402$)** và **Random Forest (`MAE = 0.2966%`, $R^2 = 0.8414$)** có độ chính xác rất sát nhau. Điều này khẳng định trong khung thời gian ngắn 1 quý, quán tính nợ xấu cực mạnh khiến Naive là chuẩn cơ sở rất khó vượt xa; giá trị gia tăng cốt lõi của `OLS No-NVB` nằm ở khả năng lượng hóa tín hiệu vĩ mô (`TUI`, `CPI`, `Credit_Growth`) và thực hiện Stress Testing kịch bản nhiều quý.

---

## CHƯƠNG 5: TỔNG HỢP INSIGHT, STRESS TESTING, WEB APP VÀ KHUYẾN NGHỊ

### 5.0. Tổng hợp Trả lời Trực diện 4 Câu hỏi Nghiên cứu Cốt lõi
Trước khi đi vào các kịch bản kiểm định sức chịu đựng và ứng dụng sản phẩm, đồ án tổng kết câu trả lời định lượng cho 4 câu hỏi nghiên cứu đã đặt ra ở Chương 1:

1. **Trả lời Câu hỏi 1 (Về Cấu trúc Phân cụm Tối ưu & Yếu tố Phân hóa):**
   - Cấu hình phân cụm có ý nghĩa nghiệp vụ tốt nhất là **$k = 4$** (Silhouette Score đạt **$0.2793$**, mức phân tách trung bình–yếu phản ánh sự chuyển tiếp liên tục giữa các ngân hàng Việt Nam nhưng tách bạch rất rõ 4 mô hình kinh doanh: *Trụ cột Big 4 & SHB (4 NH) — Tư nhân Bán lẻ Năng động (10 NH) — NHTM Nhỏ/Trung bình (12 NH) — Ngoại lệ Tái cơ cấu `NVB` (1 NH)*).
   - Trên không gian **PCA 2D (giải thích $69.49\%$ phương sai)**, trục **PC1 ($50.98\%$)** phản ánh sức khỏe quy mô và hiệu quả sinh lời/chi phí (chi phối bởi `ROE`, `ROA`, `SIZE`, `CIR`); trục **PC2 ($18.51\%$)** phản ánh đệm vốn chủ sở hữu và quán tính nợ xấu (chi phối bởi `CAR` proxy và $\rho_{\text{NPL}}$).

2. **Trả lời Câu hỏi 2 (Về Quán tính Nợ xấu $\rho$ & Bản chất Phân hóa giữa các Khối Ngân hàng):**
   - Quán tính nợ xấu toàn hệ thống của 26 ngân hàng lành mạnh đạt **$\rho = 0.8793$** (dừng yếu, $|\rho| < 1$). Khi gộp cả `NVB`, cú sốc tái cơ cấu kéo $\rho = 1.0800 > 1.0$.
   - **Sự phân hóa giữa các khối:** Cụm Trụ cột Big 4 & SHB có quán tính trung bình thấp (**$\rho = 0.41$**, trong đó `VCB` = `0.09`, `CTG` = `0.23` với biên độ NPL thực tế rất hẹp `0.6%–1.4%`), trong khi cụm Tư nhân Bán lẻ có quán tính cao hơn (**$\rho = 0.84$**, `VPB` = `0.94`, `VIB` = `0.99`) gắn với đặc thù danh mục cho vay tiêu dùng/bán lẻ cần nhiều quý xử lý.

3. **Trả lời Câu hỏi 3 (Về Năng lực Mô hình Dự báo & So sánh Naive Baseline):**
   - Trên toàn bộ 81 quan sát Test (gồm `NVB`), **OLS Loại trừ NVB đạt hạng #1 với $R^2 = 0.9411$ (`MAE = 0.4365%`)** và **Panel AR(1) Loại trừ NVB đạt $R^2 = 0.9341$ (`MAE = 0.4303%`)**, vượt xa Naive Baseline ($R^2 = 0.8508$, `MAE = 0.5407%`) và OLS 27 NH ($R^2 = 0.7579$).
   - Khi đánh giá trung thực trên riêng **26 ngân hàng lành mạnh (78 quan sát Test)**, `Naive` (`MAE 0.2885%`, $R^2 = 0.8398$), `Panel AR(1) No-NVB` (`MAE 0.2960%`, $R^2 = 0.8402$) và `Random Forest` (`MAE 0.2966%`, $R^2 = 0.8414$) gần tương đương nhau — phản ánh bản chất quán tính rất mạnh của nợ xấu theo quý.

4. **Trả lời Câu hỏi 4 (Về Phản ứng Vĩ mô Dưới Cú sốc Stress Testing Thuần Vĩ mô):**
   - Sử dụng mô hình **OLS No-NVB** với đơn vị `Credit_Growth` theo quý (QoQ) và **không nhân tay `NPL` đầu vào**, dưới Kịch bản Căng thẳng (`GDP = 3.5%`, `CPI = 105.5`, `TUI = 85`, `Credit_Growth = 5.5%/quý`, `CAR -1.5%`, `LDR +10%`), nợ xấu trung bình của 26 NH lành mạnh tăng từ **`2.11%` lên `2.49%` (+0.38%) sau 1 quý**, và nếu cú sốc kéo dài **4 quý (1 năm)** sẽ tích lũy lên **`3.48%`**, vượt trần an toàn $3.0\%$ của NHNN (Cụm Nhỏ/TB chịu áp lực nặng nhất lên tới **`3.66%`**, trong khi Cụm Big 4 & SHB thấp nhất ở **`3.04%`**).

### 5.1. Kiểm định Sức chịu đựng Rủi ro Nợ xấu (Macroeconomic Stress Testing Thuần Vĩ mô — OLS No-NVB)
Khác với cách nhân tay đầu vào, nghiên cứu giữ nguyên `NPL` gốc của từng cụm và để các cú sốc vĩ mô (`GDP`, `CPI`, `TUI`, `Credit_Growth` QoQ) cùng chỉ số nội tại (`CAR`, `ROA`, `LDR`, `CIR`) truyền dẫn tự nhiên qua phương trình **OLS No-NVB** ($\rho = 0.8601 < 1$) trong **1 quý (`t+1`, kèm KTC 95%)** và **tích lũy đệ quy 4 quý (`t+4`, 1 năm duy trì cú sốc)**:

| Thực thể / Phân cụm Ngân hàng | NPL Gốc | Phục hồi (`t+1` / `t+4`) | Cơ sở (`t+1` [KTC 95%] / `t+4`) | Căng thẳng (`t+1` [KTC 95%] / `t+4`) | Độ tăng Stress vs Cơ sở (`1Q` / `4Q`) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **26 NH Lành mạnh (Toàn ngành)** | 2.05% | 1.92% / 1.65% | **2.11%** $[2.02\%, 2.20\%]$ / **2.26%** | **2.49%** $[2.33\%, 2.65\%]$ / **3.48%** | **+0.38%** / **+1.22% (Vượt 3.0%)** |
| **Cụm 0: Trụ cột Big 4 & SHB** | 1.60% | 1.48% / 1.21% | **1.67%** $[1.55\%, 1.78\%]$ / **1.82%** | **2.04%** $[1.87\%, 2.22\%]$ / **3.04%** | **+0.38%** / **+1.22% (Tiệm cận 3.0%)** |
| **Cụm 2: Tư nhân Bán lẻ** | 1.99% | 1.87% / 1.62% | **2.06%** $[1.97\%, 2.16\%]$ / **2.23%** | **2.44%** $[2.28\%, 2.60\%]$ / **3.45%** | **+0.38%** / **+1.22% (Vượt 3.0%)** |
| **Cụm 1: NHTM Nhỏ & Trung bình** | 2.24% | 2.11% / 1.83% | **2.30%** $[2.20\%, 2.40\%]$ / **2.44%** | **2.68%** $[2.51\%, 2.85\%]$ / **3.66%** | **+0.38%** / **+1.22% (Rủi ro cao nhất)** |

*(Lưu ý làm tròn: Cột độ tăng Stress vs Cơ sở tính trên giá trị chính xác trước khi làm tròn 2 chữ số thập phân; ví dụ Cụm 0 là $2.0438\% - 1.6670\% = +0.3768\% \approx +0.38\%$.)*

![Kiểm định Sức chịu đựng Kịch bản Vĩ mô](figures/fig_15_scenario_forecast_intervals.png)

> **Phát hiện Cốt lõi từ Stress Testing Thuần Vĩ mô:**
> - **Tác động ngắn hạn 1 quý (`t+1`):** Cú sốc vĩ mô mạnh (`CPI = 105.5`, `TUI = 85`, `GDP = 3.5%`) đẩy nợ xấu tăng ngay **`+0.38` điểm phần trăm** (từ `2.11%` lên `2.49%` toàn ngành lành mạnh), chủ yếu dẫn dắt bởi `TUI` và `CPI`.
> - **Hiệu ứng khuếch đại qua quán tính sau 4 quý (`t+4`):** Nếu tình trạng căng thẳng vĩ mô kéo dài trọn 1 năm, quán tính $\rho = 0.86$ sẽ khuếch đại rủi ro khiến nợ xấu toàn ngành lành mạnh vọt lên **`3.48%`**, vượt trần an toàn $3.0\%$ của NHNN. **Cụm NHTM Nhỏ/TB** là đối tượng dễ tổn thương nhất (**`3.66%`**), trong khi **Cụm Trụ cột Big 4 & SHB** có đệm xuất phát tốt nhất (**`2.04%`** ở `t+1` và **`3.04%`** sau 1 năm cú sốc kéo dài).

### 5.2. Giới thiệu Hệ thống Ứng dụng Bảng điều khiển Tương tác (`app.py` & `demo/index.html`)
Nhằm phục vụ linh hoạt cả nhu cầu vận hành phân tích trên Python lẫn trình diễn độc lập không phụ thuộc môi trường, đồ án đóng gói đồng bộ **2 phiên bản sản phẩm** chia sẻ cùng 1 nguồn dữ liệu thực nghiệm (`data/processed/`) và hệ số `OLS No-NVB`:

1. **Ứng dụng Web App Streamlit 4 Tabs (`app.py` — Streamlit + Plotly + `statsmodels`):**
   - **Tab 1 — Bảng điểm KPI & Xu hướng Tài chính:** Tra cứu hồ sơ 27 NHTM, 6 chỉ số KPI kèm biến động theo quý (QoQ), biểu đồ Combo kết hợp đường trung bình 26 NH và trần `3.0%` NHNN, biểu đồ Radar chuẩn hóa thang `0–100` đối chiếu trung vị ngành, cùng bảng so sánh các ngân hàng cùng cụm.
   - **Tab 2 — Không gian Gom cụm & PCA 2D:** Bản đồ bong bóng tương tác 27 NHTM trên mặt phẳng PCA 2D (`69.49%` phương sai), đánh dấu nổi bật ngân hàng đang chọn, bảng đặc trưng 4 cụm và biểu đồ phân hóa quán tính nợ xấu `ρ`.
   - **Tab 3 — Dự báo Sớm & Stress Testing Nợ xấu:** Đồng bộ hoàn chỉnh 3 kịch bản định sẵn (`Baseline`, `Adverse Stress`, `Favorable`) với 9 thanh trượt tham số qua `st.session_state`, hiển thị cảnh báo 3 vùng màu (**An toàn `< 1.5%`**, **Cần chú ý `1.5% – 3.0%`**, **Báo động đỏ `> 3.0%`**), thước đo Gauge, **biểu đồ Quỹ đạo tích lũy đệ quy 4 quý (`t → t+4`)** kèm KTC 95%, và Ma trận Stress Testing toàn ngành/3 cụm.
   - **Tab 4 — Đánh giá Mô hình & Tập Test:** Chuyển đổi trực tiếp giữa 2 góc nhìn tập Test (**81 quan sát gồm `NVB`** và **78 quan sát 26 NH lành mạnh**), bảng xếp hạng 9 mô hình, biểu đồ Thực tế vs. Dự báo và bảng kiểm định sai số chuẩn mạnh **HC3** (`TUI`, `CPI`, `Credit_Growth`).
2. **Trang Web Demo Độc lập (`demo/index.html`, `demo/styles.css`, `demo/app.js`, `demo/data.js`):**
   - Tệp dữ liệu `demo/data.js` được xuất tự động từ script `src/build_web_demo_data.py` (Zero Hallucination), nhúng trực tiếp dữ liệu sạch, phân cụm, tập Test, vector hệ số và ma trận hiệp phương sai của `OLS No-NVB`.
   - Chạy trực tiếp trên trình duyệt Chrome/Edge **100% offline** (không cần cài Python/Streamlit, không phụ thuộc thư viện JS/biểu đồ CDN ngoài; font Google Fonts tùy chọn sẽ tự fallback về font hệ thống khi mất mạng), hỗ trợ chọn nhanh ngân hàng trực tiếp trên bản đồ PCA 2D và tính toán Stress Testing 1Q [KTC 95%] & 4Q khớp tuyệt đối với `statsmodels`.

### 5.3. Khuyến nghị Quản trị Rủi ro và Chiến lược Đầu tư
1. **Đối với Cơ quan Quản lý (Ngân hàng Nhà nước):**
   - Đẩy nhanh lộ trình tăng vốn điều lệ cho khối NHTM Nhà nước (Big 4) nhằm cải thiện tỷ lệ vốn chủ sở hữu trên tổng tài sản (`Equity/Assets`, proxy `CAR` hiện ở mức $6.39\%$, mỏng hơn mức $10.31\%$ của khối tư nhân), tương xứng với quy mô tài sản dẫn dắt hệ thống.
   - Thắt chặt giám sát tỷ lệ $LDR$ và khẩu vị rủi ro cho vay bất động sản/tiêu dùng tại nhóm ngân hàng bán lẻ tư nhân năng động khi tỷ lệ nợ xấu có quán tính tích tụ cao ($\rho \approx 0.84$).
   - Thúc đẩy tái cơ cấu và hợp nhất (M&A) nhóm NHTM nhỏ có chi phí vận hành $CIR > 54\%$ và nợ xấu tiệm cận $3\%$.
2. **Đối với Quản trị Nội bộ các Ngân hàng Thương mại:**
   - Xây dựng mô hình cảnh báo sớm nợ xấu (EWS) kết hợp biến trễ và dự phóng vĩ mô như mô hình đồ án đã phát triển.
   - Tăng cường bộ đệm dự phòng rủi ro tín dụng trong các quý kinh doanh thuận lợi (tham chiếu thông lệ thận trọng của nhóm dẫn đầu ngành về tỷ lệ bao phủ nợ xấu `LLR` cao — mở rộng ngoài phạm vi các cột sẵn có trong `Data.xlsx`) để chủ động xử lý nợ nội bảng khi chu kỳ suy thoái ập đến.
3. **Đối với Nhà đầu tư Tài chính & Cổ đông:**
   - *Chiến lược Phòng thủ - Giá trị:* Đầu tư vào nhóm Trụ cột Big 4 (`VCB`, `CTG`, `BID`) nhờ rủi ro tín dụng cực thấp và năng lực xử lý nợ triệt để.
   - *Chiến lược Tăng trưởng Cao (Growth/Alpha):* Đầu tư vào nhóm Tư nhân Bán lẻ (`TCB`, `MBB`, `ACB`) khi chu kỳ kinh tế bước vào giai đoạn phục hồi và nhu cầu tín dụng bán lẻ bùng nổ.

---

## KẾT LUẬN TOÀN ĐỒ ÁN

Đồ án đã hoàn thành toàn bộ các mục tiêu đặt ra, tuân thủ nguyên tắc **Zero Hallucination** (100% con số trích xuất từ 756 dòng dữ liệu sạch của `Data.xlsx`), tuân thủ nguyên tắc **Chống Rò rỉ Dữ liệu (Strict Anti-Data Leakage)**, vượt qua kiểm toán tự động `step_09_final_qa_audit.py` và triển khai đồng bộ bộ đôi sản phẩm **Streamlit Web App 4 Tabs (`app.py`)** cùng **Trang Web Demo độc lập (`demo/index.html`)**. Kết quả nghiên cứu không chỉ đáp ứng đầy đủ chuẩn mực học thuật cho môn học Phân tích Dữ liệu tại Trường Đại học Sài Gòn mà còn cung cấp những hàm ý quản trị thiết thực cho ngành Ngân hàng Thương mại Việt Nam.
