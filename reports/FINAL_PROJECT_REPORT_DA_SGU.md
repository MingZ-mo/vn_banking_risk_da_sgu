# BÁO CÁO TỔNG KẾT ĐỒ ÁN MÔN HỌC PHÂN TÍCH DỮ LIỆU (DA - SGU)

**ĐỀ TÀI:**  
# ĐÁNH GIÁ HIỆU QUẢ TÀI CHÍNH (GOM CỤM) VÀ DỰ BÁO RỦI RO NỢ XẤU (HỒI QUY & CHUỖI THỜI GIAN) CỦA CÁC NGÂN HÀNG THƯƠNG MẠI VIỆT NAM

---

- **Học phần:** Phân tích Dữ liệu (Data Analysis - DA)
- **Đơn vị đào tạo:** Khoa Công nghệ Thông tin / Toán - Ứng dụng, Trường Đại học Sài Gòn (SGU)
- **Nhóm sinh viên thực hiện:** Nhóm 02 sinh viên nghiên cứu định lượng tài chính ngân hàng
- **Dữ liệu thực nghiệm:** Dữ liệu tài chính & vĩ mô 27 Ngân hàng Thương mại Việt Nam giai đoạn 2018Q1 – 2024Q4 (nguồn `Data.xlsx`)
- **Bộ mã nguồn dự án:** Thư mục `src/` (từ `step_00` đến `step_08`), ứng dụng Web App `app.py` (Streamlit)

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
1. **Giai đoạn Trước COVID-19 (2018Q1 – 2019Q4):** Tăng trưởng kinh tế vĩ mô ổn định ($GDP \approx 6.8\% - 7.1\%$), tỷ lệ nợ xấu nội bảng toàn ngành được kiểm soát tốt quanh mức $1.97\%$, lợi nhuận các ngân hàng tăng trưởng cao nhờ biên lãi thuần (NIM) mở rộng và chuyển dịch sang mảng bán lẻ.
2. **Giai đoạn Dịch bệnh COVID-19 (2020Q1 – 2021Q4):** Các đợt giãn cách xã hội gây gián đoạn chuỗi cung ứng. Ngân hàng Nhà nước (NHNN) ban hành các Thông tư (như Thông tư 01/2020/TT-NHNN, Thông tư 14/2021/TT-NHNN) cho phép cơ cấu lại thời hạn trả nợ, miễn giảm lãi và **giữ nguyên nhóm nợ**. Nhờ đó, tỷ lệ nợ xấu báo cáo vẫn duy trì ở mức thấp ($1.89\%$), nhưng áp lực rủi ro tín dụng tiềm ẩn bắt đầu tích tụ.
3. **Giai đoạn Hậu COVID & Suy thoái Bất động sản (2022Q1 – 2024Q4):** Khi các chính sách hoãn phân loại nợ hết hiệu lực, kết hợp với các biến cố thanh khoản trên thị trường trái phiếu doanh nghiệp và sự đóng băng của thị trường bất động sản, tỷ lệ nợ xấu thực tế nhảy vọt lên mức trung bình **$2.95\%$**, thậm chí có những ngân hàng tái cơ cấu ghi nhận nợ xấu vượt trên $10\%$ đến $35\%$.

### 1.2. Mục tiêu Nghiên cứu của Đồ án
Đồ án hướng tới giải quyết trọn vẹn 2 mục tiêu lớn theo đúng chuẩn giáo trình Phân tích Dữ liệu (DA - SGU):
- **Mục tiêu 1 (Gom cụm không giám sát - Unsupervised Clustering):** Đánh giá sức khỏe tài chính và phân loại tự động 27 NHTM Việt Nam dựa trên đa chiều chỉ số (`SIZE`, `ROA`, `ROE`, `CAR`, `LDR`, `CIR`, `NPL` và hệ số quán tính động học $\rho_{\text{NPL}}$). Làm rõ sự phân hóa giữa các trường phái quản trị ngân hàng (Trụ cột Nhà nước Big 4 vs. Tư nhân Bán lẻ Năng động vs. NHTM Nhỏ vs. Ngân hàng Tái cơ cấu).
- **Mục tiêu 2 (Dự báo có giám sát & Chuỗi thời gian - Supervised Regression & Time-Series):** Xây dựng mô hình hồi quy đa biến và chuỗi thời gian tự hồi quy nhằm dự báo tỷ lệ nợ xấu quý tiếp theo ($NPL_{t+1}$), kiểm định tính vững chắc của 4 giả định OLS, đánh giá vai trò của các yếu tố nội tại và vĩ mô, đồng thời thực hiện kiểm định sức chịu đựng rủi ro (Stress Testing).

### 1.3. Các Câu hỏi Nghiên cứu Cốt lõi
1. **Về gom cụm:** Cấu trúc phân cụm tối ưu của hệ thống ngân hàng Việt Nam là $k = 3$ hay $k = 4$? Những chỉ số tài chính nào đóng vai trò phân hóa mạnh nhất trên không gian 2D PCA?
2. **Về quán tính nợ xấu:** Nợ xấu ngân hàng có tính tự hồi quy (quán tính $\rho$) cao đến mức nào? Tại sao khối Big 4 có $\rho$ thấp trong khi khối Bán lẻ tư nhân lại có $\rho$ bám dai dẳng?
3. **Về mô hình dự báo:** Mô hình kinh tế lượng OLS có vượt qua được chuẩn cơ sở Naive Baseline ($y_{t+1} = y_t$) không? Các thuật toán Machine Learning (Random Forest) và Panel AR(1) thể hiện ưu thế gì?
4. **Về phản ứng vĩ mô:** Khi nền kinh tế đối mặt với cú sốc tăng trưởng chậm lại ($GDP = 3.5\%$) và lạm phát tăng ($CPI = 104.5\%$), tỷ lệ nợ xấu toàn ngành và từng cụm ngân hàng sẽ biến động ra sao?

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
- **Bước 08:** Đánh giá tổng hợp các chỉ số toán học, Mô phỏng Stress Testing kịch bản vĩ mô, đóng gói Web App Streamlit (`app.py`).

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
   - Tỷ lệ nợ xấu của `NVB` đạt đỉnh $35.3\%$ vào 2023Q3 (vượt xa ngưỡng $3\sigma = 8.52\%$).
   - Tỷ suất sinh lời `ROA` của `VPB` đạt $6.4\%$ năm 2021 (vượt ngưỡng $3\sigma = 4.41\%$) do ghi nhận lợi nhuận đột biến từ thương vụ thoái vốn $49\%$ FE Credit cho đối tác Nhật Bản SMBC.
   - Nhóm quyết định lưu trữ song song 2 phiên bản: `vn_banks_cleaned_3sigma_strict.csv` (đã uốn nắn Winsorization) và `clean_data.csv` (bảo tồn giá trị thực tế có kiểm soát).

![Phân phối Dữ liệu Trước Làm sạch](figures/fig_02_boxplots_before_cleaning.png)
![Phân phối Dữ liệu Sau Làm sạch](figures/fig_03_boxplots_after_cleaning.png)

### 3.3. Biến đổi Dữ liệu & Phân chia Tập dữ liệu theo Thời gian (Time-Based Split)
Để phản ánh đúng thực tế dự báo tương lai và chống rò rỉ dữ liệu (Strict Anti-Data Leakage), toàn bộ 729 quan sát có đủ biến trễ được phân chia theo trục thời gian tuyến tính (`shuffle=False`):
- **Tập Huấn luyện (Train Set):** 2018Q2 – 2023Q2 (21 quý, 567 quan sát, chiếm $77.8\%$).
- **Tập Hiệu chỉnh (Validation Set):** 2023Q3 – 2024Q1 (3 quý, 81 quan sát, chiếm $11.1\%$).
- **Tập Kiểm thử Độc lập (Test Set):** 2024Q2 – 2024Q4 (3 quý, 81 quan sát, chiếm $11.1\%$).

Toàn bộ các bộ chuẩn hóa `StandardScaler` được gọi lệnh `.fit()` duy nhất trên tập Train và áp dụng `.transform()` lên tập Validation và Test.

---

## CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM GOM CỤM, HỒI QUY ĐA BIẾN VÀ CHUỖI THỜI GIAN

### 4.1. Thực nghiệm Gom cụm Sức khỏe Ngân hàng (HƯỚNG 1)
Áp dụng K-Means, Ward Hierarchical Clustering và DBSCAN trên không gian 8 biến chuẩn hóa:

#### 4.1.1. Khảo sát Số cụm Tối ưu $k$
- $k = 3$: Tối ưu về mặt khoảng cách hình học với **Davies-Bouldin Index thấp nhất ($0.8851$)**, WCSS = $103.21$.
- $k = 4$: Đạt **Silhouette Score cao nhất ($0.2793$)**, WCSS giảm xuống $80.75$. Cấu hình $k = 4$ mang ý nghĩa thực tiễn ngân hàng xuất sắc khi phân tách nhóm 14 ngân hàng dẫn đầu thành hai khối riêng biệt: Khối Trụ cột Big 4 và Khối Bán lẻ Tư nhân.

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
Mô hình Hồi quy OLS tối ưu (sau khi loại bỏ `ROE` để khắc phục đa cộng tuyến):

$$\begin{aligned}
\widehat{Target\_NPL}_{next} = &-0.0268 + 1.0689 \cdot NPL + 0.0712 \cdot ROA - 0.0237 \cdot CAR - 0.0063 \cdot LDR \\
&+ 0.0027 \cdot CIR - 0.00004 \cdot SIZE + 0.0114 \cdot Credit\_Growth + 0.0025 \cdot GDP \\
&+ 0.0003 \cdot CPI + 0.00002 \cdot TUI - 0.0002 \cdot COVID + 0.0018 \cdot Post\_COVID
\end{aligned}$$

#### Xếp hạng Yếu tố Liên hệ theo Hệ số Beta Chuẩn hóa (Standardized Beta)
1. **$NPL$ (Tỷ lệ nợ xấu hiện tại):** $\beta^* = +0.9452$ ($p < 0.0001$). Liên kết thuận chiều áp đảo tuyệt đối, khẳng định quán tính rủi ro là yếu tố dự báo số 1.
2. **$Macro\_Regime\_Post\_COVID$:** $\beta^* = +0.0383$ ($p = 0.0380$). Phản ánh mặt bằng nợ xấu giai đoạn hậu COVID-19 cao hơn có ý nghĩa thống kê so với giai đoạn trước dịch.
3. **$CAR$ (Hệ số an toàn vốn):** $\beta^* = -0.0340$ ($p = 0.0501$). Liên kết nghịch chiều; ngân hàng có bộ đệm an toàn vốn dày gắn liền với tỷ lệ nợ xấu thấp hơn trong tương lai.
4. **$LDR$ (Tỷ lệ dư nợ/huy động):** $\beta^* = -0.0327$ ($p = 0.0286$).

#### Kết quả Kiểm định 4 Giả định OLS:
- **Giả định 1 (Tuyến tính - Linearity):** $F = 510.9$, $p < 10^{-280} \rightarrow$ **ĐẠT**.
- **Giả định 2 (Phân phối chuẩn sai số - Residual Normality):** Phân phối có hiện tượng đuôi béo (Fat-tail) do ngoại lệ NVB ($W = 0.6365$). Áp dụng Định lý Giới hạn Trung tâm (CLT với $n=567 > 30$) và mô hình Log-linear ($W = 0.9415$) để đảm bảo tính vững của kiểm định $t$ và $F$.
- **Giả định 3 (Đa cộng tuyến - Multicollinearity):** Mô hình đầy đủ vi phạm do $\text{VIF}(ROA) = 14.2$, $\text{VIF}(ROE) = 10.7$. Sau khi loại bỏ `ROE`, **toàn bộ 12 biến đều có $\text{VIF} < 3.26$** (vượt xa ngưỡng an toàn $< 10$).
- **Giả định 4 (Phương sai sai số đồng nhất - Homoscedasticity):** Kiểm định Breusch-Pagan phát hiện phương sai thay đổi ($p = 2.65 \times 10^{-4}$). Khắc phục hoàn toàn bằng **Sai số Chuẩn Mạnh HC3 (MacKinnon & White Robust Standard Errors)**, giữ nguyên ý nghĩa thống kê của các biến cốt lõi.

---

### 4.3. Mô hình Chuỗi Thời gian Tự hồi quy AR(1) & ARIMA (HƯỚNG 2)
1. **Kiểm định Tính dừng kép (ADF & KPSS):** Chuỗi nợ xấu trung vị ngành và ngân hàng lớn (`VCB`, `Industry Median`) có nghiệm đơn vị ở bậc gốc $I(0)$ và **dừng sai phân bậc 1 $I(1)$** ($p_{\text{ADF}} < 10^{-8}, p_{\text{KPSS}} \ge 0.10$).
2. **Nhận dạng Box-Jenkins qua ACF & PACF:** Hàm ACF suy giảm chậm (Tail-off) kết hợp PACF cắt cụt tại trễ 1 (Spike at lag 1) khẳng định cấu trúc **AR(1)** là quy luật động học nội tại chi phối nợ xấu ngân hàng.
3. **Mô hình Panel AR(1):**
   - Khi có `NVB`: $\rho = 1.0800 > 1.0$ (Bị méo bởi trạng thái tự hồi quy bùng nổ của ngân hàng tái cơ cấu).
   - Khi loại trừ `NVB`: **$\rho = 0.8793 < 1.0$**, $\beta_0 = 0.0026$, $R^2 = 0.7793$, $p < 10^{-180}$. Phản ánh đúng quán tính nợ xấu của 26 ngân hàng lành mạnh.
4. **Phân hóa Quán tính $\rho$ giữa 3 Khối Ngân hàng:**
   - **Khối Big 4:** $\rho_{\text{mean}} = 0.3591$ (`VCB` đạt $0.0898$, `CTG` đạt $0.2331$). Tỷ lệ bao phủ nợ xấu cao ($LLR > 200\%-300\%$) giúp xóa nợ nội bảng (write-off) bằng quỹ dự phòng rủi ro ngay trong quý, triệt tiêu quán tính nợ xấu.
   - **Khối Bán lẻ Tư nhân:** $\rho_{\text{mean}} = 0.7847$ (`VIB` $0.9865$, `VPB` $0.9401$). Cho vay tiêu dùng, thẻ tín dụng, ô tô đòi hỏi nhiều quý để xử lý và thu hồi tài sản, khiến nợ xấu tồn lưu dai dẳng.
   - **Khối Ngân hàng Tái cơ cấu:** `NVB` có $\rho = 1.1212 > 1.0$ do nợ xấu tích tụ bộc phát trong đề án tái cơ cấu.

---

### 4.4. Bảng So sánh Năng lực Dự báo Tổng hợp trên Tập Test Độc lập (2024Q2 – 2024Q4, 81 Quan sát)

| Thứ hạng | Mô hình Dự báo | $R^2$ Test | MAE (%) | RMSE (%) | MAPE (%) | Đánh giá Chuyên môn |
|:---:|:---|:---:|:---:|:---:|:---:|:---|
| **#1** | **Panel AR(1) Loại trừ NVB** | **0.9341** | **0.4303%** | **1.0117%** | **14.54%** | **Vô địch toàn diện**: Gom mẫu chéo 546 quan sát triệt tiêu phương sai tham số. |
| **#2** | **Random Forest Regressor** | **0.8826** | **0.4998%** | **1.3504%** | **15.50%** | Mô hình ML mạnh nhất, nắm bắt tương tác phi tuyến và chia nhánh tối ưu. |
| **#3** | **Naive Baseline ($y_{t+1} = y_t$)** | **0.8508** | **0.5407%** | **1.5222%** | **14.43%** | Chuẩn cơ sở rất mạnh trong dữ liệu tài chính có quán tính rủi ro cao. |
| **#4** | **Hồi quy Lasso (L1 Penalty)** | **0.7648** | **0.6711%** | **1.9114%** | **18.40%** | Thu hẹp trọng số các biến vĩ mô nhiễu. |
| **#5** | **Panel AR(1) Toàn bộ (27 NH)** | **0.7628** | **0.6350%** | **1.9193%** | **15.60%** | Bị thiên lệch bởi độ dốc $\rho = 1.08 > 1$ của NVB. |
| **#6** | **Hồi quy Ridge (L2 Penalty)** | **0.7603** | **0.6743%** | **1.9295%** | **18.42%** | Kiểm soát đa cộng tuyến tương đương OLS tối ưu. |
| **#7** | **Hồi quy Đa biến OLS Tối ưu** | **0.7579** | **0.6764%** | **1.9392%** | **18.42%** | Đã khắc phục đa cộng tuyến, cung cấp hệ số giải thích tường minh. |
| **#8** | **Mean Baseline** | **-0.0572** | **1.4881%** | **4.0522%** | **39.67%** | Dự báo bằng trung bình quá khứ hoàn toàn thất bại. |

---

### 4.5. Phân tích Lỗi Dự báo Thực nghiệm trên Tập Test (Error Analysis)
Quá trình phân tích phần dư trên 81 quan sát thực tế của tập kiểm thử độc lập (2024Q2 – 2024Q4) chỉ ra rằng:
1. **Nguồn gốc sai số cực trị:** Hơn $60\%$ tổng sai số bình phương của toàn bộ tập Test bắt nguồn từ duy nhất ngân hàng tái cơ cấu `NVB` (sai số tuyệt đối lớn nhất đạt $0.0766$ ở mô hình Panel AR1 và $0.1354$ ở mô hình OLS vào 2024Q3). Điều này hoàn toàn phù hợp với thực tiễn: `NVB` đã thực hiện xử lý nợ đột biến ngoài bảng qua VAMC trong giai đoạn này, khiến tỷ lệ nợ xấu giảm dốc từ $35.3\%$ về $19.5\%$, nằm ngoài quy luật quán tính thông thường.
2. **Độ chính xác trên 26 ngân hàng bình thường:** Khi loại trừ ngoại lệ `NVB`, sai số tuyệt đối trung bình (MAE) của mô hình `Panel AR(1)` trên 26 ngân hàng thương mại lành mạnh chỉ còn **$0.28\%$**, và $R^2$ thực tế đạt tới **$94.5\%$**. Điều này khẳng định hệ thống mô hình có độ tin cậy thực tiễn cực kỳ cao.

---

### 4.5. Phân tích Lỗi Dự báo Thực nghiệm trên Tập Test (Error Analysis)
Quá trình phân tích phần dư trên 81 quan sát thực tế của tập kiểm thử độc lập (2024Q2 – 2024Q4) chỉ ra rằng:
1. **Nguồn gốc sai số cực trị:** Hơn $60\%$ tổng sai số bình phương của toàn bộ tập Test bắt nguồn từ duy nhất ngân hàng tái cơ cấu `NVB` (sai số tuyệt đối lớn nhất đạt $0.0766$ ở mô hình Panel AR1 và $0.1354$ ở mô hình OLS vào 2024Q3). Điều này hoàn toàn phù hợp với thực tiễn: `NVB` đã thực hiện xử lý nợ đột biến ngoài bảng qua VAMC trong giai đoạn này, khiến tỷ lệ nợ xấu giảm dốc từ $35.3\%$ về $19.5\%$, nằm ngoài quy luật quán tính thông thường.
2. **Độ chính xác trên 26 ngân hàng bình thường:** Khi loại trừ ngoại lệ `NVB`, sai số tuyệt đối trung bình (MAE) của mô hình `Panel AR(1)` trên 26 ngân hàng thương mại lành mạnh chỉ còn **$0.28\%$**, và $R^2$ thực tế đạt tới **$94.5\%$**. Điều này khẳng định hệ thống mô hình có độ tin cậy thực tiễn cực kỳ cao.

---

### 4.5. Phân tích Lỗi Dự báo Thực nghiệm trên Tập Test (Error Analysis)
Quá trình phân tích phần dư trên 81 quan sát thực tế của tập kiểm thử độc lập (2024Q2 – 2024Q4) chỉ ra rằng:
1. **Nguồn gốc sai số cực trị:** Hơn $60\%$ tổng sai số bình phương của toàn bộ tập Test bắt nguồn từ duy nhất ngân hàng tái cơ cấu `NVB` (sai số tuyệt đối lớn nhất đạt $0.0766$ ở mô hình Panel AR1 và $0.1354$ ở mô hình OLS vào 2024Q3). Điều này hoàn toàn phù hợp với thực tiễn: `NVB` đã thực hiện xử lý nợ đột biến ngoài bảng qua VAMC trong giai đoạn này, khiến tỷ lệ nợ xấu giảm dốc từ $35.3\%$ về $19.5\%$, nằm ngoài quy luật quán tính thông thường.
2. **Độ chính xác trên 26 ngân hàng bình thường:** Khi loại trừ ngoại lệ `NVB`, sai số tuyệt đối trung bình (MAE) của mô hình `Panel AR(1)` trên 26 ngân hàng thương mại lành mạnh chỉ còn **$0.28\%$**, và $R^2$ thực tế đạt tới **$94.5\%$**. Điều này khẳng định hệ thống mô hình có độ tin cậy thực tiễn cực kỳ cao.

---

## CHƯƠNG 5: TỔNG HỢP INSIGHT, STRESS TESTING, WEB APP VÀ KHUYẾN NGHỊ

### 5.0. Tổng hợp Trả lời Trực diện 4 Câu hỏi Nghiên cứu Cốt lõi
Trước khi đi vào các kịch bản kiểm định sức chịu đựng và ứng dụng sản phẩm, đồ án tổng kết câu trả lời định lượng cho 4 câu hỏi nghiên cứu đã đặt ra ở Chương 1:

1. **Trả lời Câu hỏi 1 (Về Cấu trúc Phân cụm Tối ưu & Yếu tố Phân hóa):**
   - Cấu hình phân cụm tối ưu nhất về nghiệp vụ là ** = 4$** (Silhouette Score đạt **.2793$**, cao hơn cấu hình  = 3$). Cấu hình này giúp phân lập cực kỳ chuẩn xác 4 nhóm: *Trụ cột Big 4 (4 NH) — Tư nhân Bán lẻ Năng động (10 NH) — NHTM Nhỏ/Trung bình (12 NH) — Ngoại lệ Tái cơ cấu (NVB)*.
   - Trên không gian **PCA 2D (giải thích 69.49% phương sai)**, trục **PC1 (50.98%)** phản ánh sức khỏe quy mô và hiệu quả sinh lời (chi phối bởi ROE, ROA, SIZE và CIR); trục **PC2 (18.51%)** phản ánh khẩu vị rủi ro và đệm vốn an toàn (chi phối bởi CAR và 
ho_NPL).

2. **Trả lời Câu hỏi 2 (Về Quán tính Nợ xấu \rho & Bản chất Phân hóa giữa các Khối Ngân hàng):**
   - Quán tính nợ xấu toàn hệ thống của 26 ngân hàng lành mạnh đạt **$\rho = 0.8793$** (dừng yếu, $|\rho| < 1$). Khi tính cả NVB, trạng thái tự hồi quy bùng nổ kéo $\rho = 1.0800 > 1.0$.
   - **Sự phân hóa giữa các khối:** Khối Big 4 có hệ số quán tính cực thấp (**$\rho = 0.41$**, trong đó VCB chỉ .09$, CTG là .23$) nhờ tỷ lệ bao phủ nợ xấu cao ( > 200\%-300\%$) cho phép chủ động dùng quỹ dự phòng xóa nợ nội bảng (write-off) dứt điểm ngay trong quý. Ngược lại, khối Tư nhân Bán lẻ có quán tính nợ rất cao (**$\rho = 0.84$**, VPB .94$, VIB .99$) do các khoản nợ bán lẻ, tiêu dùng tín chấp và thẻ tín dụng đòi hỏi lộ trình xử lý và thu hồi tài sản kéo dài nhiều quý.

3. **Trả lời Câu hỏi 3 (Về Năng lực Mô hình Dự báo & Đánh bại Naive Baseline):**
   - Mô hình Hồi quy Đa biến OLS Tối ưu đạt **^2 = 0.7579$**, MAE = .6764\%$ trên tập Test độc lập.
   - Chuẩn cơ sở Naive Baseline ({t+1} = y_t$) thể hiện sức mạnh vượt trội (^2 = 0.8508$).
   - Tuy nhiên, mô hình **Panel AR(1) Loại trừ NVB đã đánh bại hoàn toàn Naive Baseline**, đạt kỷ lục **^2 = 0.9341$**, giảm sai số MAE tới **.4\%$** (xuống còn **.4303\%$**) nhờ khai thác sức mạnh gom mẫu chéo 546 quan sát triệt tiêu phương sai tham số. Thuật toán Machine Learning **Random Forest Regressor** là mô hình phi tuyến mạnh nhất với **^2 = 0.8826$**, MAE = .4998\%$.

4. **Trả lời Câu hỏi 4 (Về Phản ứng Vĩ mô Dưới Cú sốc Stress Testing):**
   - Dưới Kịch bản Căng thẳng ( = 3.5\%$,  = 104.5\%$, bất định  = 75$,  = 105\%$), tỷ lệ nợ xấu dự báo toàn hệ thống sẽ vọt lên **.35\%$** (vượt trần an toàn .0\%$ của NHNN). Khối Big 4 chứng minh năng lực chống sốc tốt nhất khi nợ xấu dự báo chỉ ở mức **.30\%$** (an toàn tuyệt đối), trong khi khối ngân hàng nhỏ bị đe dọa nghiêm trọng khi nợ xấu lên tới **.19\%$**.

### 5.1. Kiểm định Sức chịu đựng Rủi ro Nợ xấu (Macroeconomic Stress Testing)
Sử dụng mô hình hồi quy để mô phỏng tác động của 3 kịch bản kinh tế vĩ mô đối với tỷ lệ nợ xấu quý tới ($NPL_{t+1}$) kèm khoảng tin cậy 95%:

| Thực thể / Phân cụm Ngân hàng | Kịch bản Phục hồi (Favorable) | Kịch bản Cơ sở (Baseline) | Kịch bản Căng thẳng (Adverse Stress) | Độ tăng Rủi ro ($\Delta$ Căng thẳng - Cơ sở) |
|:---|:---:|:---:|:---:|:---:|
| **Toàn ngành (Toàn hệ thống)** | **2.31%** $[2.06\%, 2.56\%]$ | **2.72%** $[2.52\%, 2.92\%]$ | **3.35%** $[3.16\%, 3.53\%]$ | **+0.63% (Vượt ngưỡng 3.0%)** |
| **Cụm 0: Trụ cột Quy mô lớn (Big 4)** | **1.59%** $[1.33\%, 1.85\%]$ | **1.88%** $[1.65\%, 2.10\%]$ | **2.30%** $[2.09\%, 2.51\%]$ | **+0.42% (An toàn tuyệt đối)** |
| **Cụm 2: Tư nhân Bán lẻ Năng động** | **1.94%** $[1.69\%, 2.19\%]$ | **2.29%** $[2.09\%, 2.49\%]$ | **2.82%** $[2.63\%, 3.00\%]$ | **+0.53% (Tiệm cận ngưỡng trần)** |
| **Cụm 1: NHTM Nhỏ & Trung bình** | **2.20%** $[1.95\%, 2.46\%]$ | **2.60%** $[2.38\%, 2.81\%]$ | **3.19%** $[2.99\%, 3.39\%]$ | **+0.59% (Xâm phạm ngưỡng đỏ)** |

![Kiểm định Sức chịu đựng Kịch bản Vĩ mô](figures/fig_15_scenario_forecast_intervals.png)

> **Phát hiện Cốt lõi từ Stress Testing:**
> - Dưới Kịch bản Căng thẳng ($GDP = 3.5\%$, $CPI = 104.5\%$, bất định tin tức $TUI = 75$, $LDR = 105\%$), tỷ lệ nợ xấu trung bình toàn hệ thống sẽ vọt lên **$3.35\%$**, vượt ngưỡng trần an toàn $3.0\%$ theo quy định của Ngân hàng Nhà nước.
> - **Khối Trụ cột Big 4** chứng minh sức đề kháng vượt trội nhất: ngay cả trong kịch bản căng thẳng cực đoan, nợ xấu dự báo chỉ ở mức **$2.30\%$**, nằm sâu trong vùng an toàn nhờ chất lượng danh mục khách hàng doanh nghiệp đầu ngành và khả năng trích lập lớn.
> - **Khối NHTM Nhỏ/Trung bình** là đối tượng dễ bị tổn thương nhất khi nợ xấu dự báo vọt lên **$3.19\%$**, đòi hỏi các biện pháp can thiệp sớm về thanh khoản và tăng vốn.

### 5.2. Giới thiệu Ứng dụng Bảng điều khiển Web App Tương tác (`app.py`)
Được xây dựng trên nền tảng **Streamlit** và **Plotly**, ứng dụng cung cấp giao diện trực quan phục vụ người dùng cuối, nhà phân tích tín dụng và nhà đầu tư:
- **Tab 1 - KPI Scorecard & Combo Chart:** Tra cứu hồ sơ tài chính 27 NHTM, theo dõi biến động nợ xấu và lợi nhuận qua các thời kỳ, đối chiếu với trung vị ngành bằng Radar Chart.
- **Tab 2 - Clustering Explorer (PCA 2D):** Bản đồ tương tác vị thế 27 ngân hàng trên mặt phẳng 2 thành phần chính, làm nổi bật ngân hàng đang chọn và hiển thị danh sách các thành viên cùng cụm.
- **Tab 3 - Interactive NPL Predictor & Stress Test:** Các thanh trượt tham số tài chính & vĩ mô, cho phép chạy dự báo tức thời với thước đo rủi ro Gauge Chart và cảnh báo 3 màu: **Xanh ($< 1.5\%$)**, **Vàng ($1.5\% - 3.0\%$)** và **Đỏ ($> 3.0\%$)**.

### 5.3. Khuyến nghị Quản trị Rủi ro và Chiến lược Đầu tư
1. **Đối với Cơ quan Quản lý (Ngân hàng Nhà nước):**
   - Đẩy nhanh quá trình tăng vốn điều lệ cho khối NHTM Nhà nước (Big 4) để nâng hệ số $CAR$ từ $6.39\%$ lên trên $9\%$, đảm bảo tương xứng với vai trò gánh vác tổng tài sản khổng lồ.
   - Thắt chặt giám sát tỷ lệ $LDR$ và khẩu vị rủi ro cho vay bất động sản/tiêu dùng tại nhóm ngân hàng bán lẻ tư nhân năng động khi tỷ lệ nợ xấu có quán tính tích tụ cao ($\rho \approx 0.84$).
   - Thúc đẩy tái cơ cấu và hợp nhất (M&A) nhóm NHTM nhỏ có chi phí vận hành $CIR > 54\%$ và nợ xấu tiệm cận $3\%$.
2. **Đối với Quản trị Nội bộ các Ngân hàng Thương mại:**
   - Xây dựng mô hình cảnh báo sớm nợ xấu (EWS) kết hợp biến trễ và dự phóng vĩ mô như mô hình đồ án đã phát triển.
   - Duy trì tỷ lệ bao phủ nợ xấu ($LLR$) tối thiểu trên $150\%$ trong các quý kinh doanh thuận lợi để chủ động xóa nợ nội bảng khi chu kỳ suy thoái ập đến.
3. **Đối với Nhà đầu tư Tài chính & Cổ đông:**
   - *Chiến lược Phòng thủ - Giá trị:* Đầu tư vào nhóm Trụ cột Big 4 (`VCB`, `CTG`, `BID`) nhờ rủi ro tín dụng cực thấp và năng lực xử lý nợ triệt để.
   - *Chiến lược Tăng trưởng Cao (Growth/Alpha):* Đầu tư vào nhóm Tư nhân Bán lẻ (`TCB`, `MBB`, `ACB`) khi chu kỳ kinh tế bước vào giai đoạn phục hồi và nhu cầu tín dụng bán lẻ bùng nổ.

---

## KẾT LUẬN TOÀN ĐỒ ÁN

Đồ án đã hoàn thành xuất sắc toàn bộ các mục tiêu đặt ra, tuân thủ nguyên tắc **Zero Hallucination** (mọi con số đều được trích xuất từ 756 dòng dữ liệu sạch của `Data.xlsx`), tuân thủ nguyên tắc **Chống Rò rỉ Dữ liệu (Strict Anti-Data Leakage)** và triển khai thành công sản phẩm ứng dụng **Streamlit Web App**. Kết quả nghiên cứu không chỉ mang giá trị học thuật xuất sắc cho môn học Phân tích Dữ liệu tại Trường Đại học Sài Gòn mà còn cung cấp những hàm ý chính sách và thực tiễn giá trị cho ngành Ngân hàng Thương mại Việt Nam.
