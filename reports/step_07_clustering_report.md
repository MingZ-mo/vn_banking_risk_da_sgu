# BÁO CÁO NGHIÊN CỨU BƯỚC 07: GOM CỤM ĐÁNH GIÁ SỨC KHỎE TÀI CHÍNH & QUẢN TRỊ RỦI RO NGÂN HÀNG

**Đề tài**: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu của các NHTM Việt Nam
**Quy chuẩn thực hiện**: DA - SGU Pipeline (K-Means, Ward Hierarchical Clustering, DBSCAN & PCA Biplot)

---

## 1. MỤC TIÊU VÀ Ý NGHĨA KHOA HỌC CỦA BÀI TOÁN GOM CỤM

Trong phân tích định lượng ngành ngân hàng, việc xếp hạng hoặc phân nhóm theo quy mô tổng tài sản thuần túy thường bỏ qua sự khác biệt căn bản về **mô hình kinh doanh, hiệu quả chi phí, đòn bẩy tài chính và khẩu vị rủi ro**. Một ngân hàng có tổng tài sản lớn chưa chắc đã có hiệu quả sinh lời vượt trội, và một ngân hàng có tỷ lệ sinh lời cao có thể đang tích tụ rủi ro nợ xấu tiềm tàng.

Bước 07 áp dụng các thuật toán học máy không giám sát (Unsupervised Machine Learning) nhằm phân nhóm khách quan 27 Ngân hàng Thương mại Việt Nam trên không gian **8 biến chuẩn hóa** gồm 7 chỉ số tài chính tĩnh kết hợp 1 chỉ số động học được kế thừa trực tiếp từ Bước 06:
1. `SIZE`: Quy mô log tự nhiên tổng tài sản (Đại diện sức mạnh mạng lưới và khả năng huy động vốn).
2. `ROA`: Tỷ suất sinh lời trên tổng tài sản (Đo lường năng lực khai thác tài sản).
3. `ROE`: Tỷ suất sinh lời trên vốn chủ sở hữu (Đo lường hiệu quả sinh lời cho cổ đông).
4. `CAR`: Tỷ lệ vốn chủ sở hữu / Tổng tài sản (`Equity/Assets` — Proxy bộ đệm vốn từ BCTC công khai, khác với hệ số CAR Basel II tính trên tài sản có rủi ro RWA).
5. `LDR`: Tỷ lệ dư nợ cho vay / Tiền gửi khách hàng (Đo lường mức độ sử dụng vốn và rủi ro thanh khoản).
6. `CIR`: Tỷ lệ chi phí hoạt động / Tổng thu nhập (Đo lường hiệu quả quản trị vận hành và tối ưu hóa bộ máy).
7. `NPL`: Tỷ lệ nợ xấu bình quân (Đo lường rủi ro tín dụng danh mục hiện hữu).
8. `rho_NPL`: Hệ số quán tính nợ xấu từ mô hình AR(1) ở Bước 06 (ước lượng trên tập Train `2018Q2–2023Q2`, trong khi 7 chỉ số tĩnh tính trung bình toàn giai đoạn `2018Q1–2024Q4` để mô tả hồ sơ sức khỏe dài hạn).

## 2. NGUYÊN LÝ THUẬT TOÁN & BỘ TIÊU CHUẨN ĐÁNH GIÁ (DÀNH CHO NEWBIE)

### 2.1. Thuật toán K-Means Clustering
- **Nguyên lý hoạt động**: K-Means phân chia $N$ quan sát thành $k$ cụm sao cho tổng khoảng cách bình phương từ mỗi quan sát tới tâm cụm (Centroid) tương ứng là nhỏ nhất (tối thiểu hóa hàm mục tiêu WCSS - Within-Cluster Sum of Squares, hay còn gọi là `Inertia`).
- **Hạn chế và Cách khắc phục**: K-Means nhạy cảm với khởi tạo tâm ban đầu và các điểm dữ liệu dị biệt (Outliers). Đồ án khắc phục bằng cách chạy `n_init=10` lần với các khởi tạo khác nhau, cố định `random_state=42`, và kết hợp thuật toán DBSCAN để kiểm chứng ngoại lệ.

### 2.2. Thuật toán Phân cấp Phân đoạn (Agglomerative Hierarchical Clustering - Ward Linkage)
- **Nguyên lý hoạt động**: Bắt đầu bằng việc coi mỗi ngân hàng là một cụm độc lập, sau đó tuần tự hợp nhất từng cặp cụm theo tiêu chí **Ward's Minimum Variance Method** (chọn cặp cụm khi hợp nhất làm tăng phương sai nội cụm ít nhất). Quá trình này được trực quan hóa bằng biểu đồ hình cây (**Dendrogram**).

### 2.3. Các chỉ số Đánh giá Cụm Tối ưu
1. **Phương pháp Điểm uốn Elbow (WCSS/Inertia)**: Vẽ đồ thị $WCSS$ theo số cụm $k$. Điểm uốn (Elbow point) là vị trí mà từ đó tốc độ giảm của sai số chậm lại rõ rệt.
2. **Hệ số Dáng bóng Silhouette Score ($S$)**:
   $$S_i = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
   Trong đó $a(i)$ là khoảng cách trung bình nội cụm, $b(i)$ là khoảng cách trung bình tới cụm gần nhất tiếp theo. Giá trị $S \in [-1, 1]$. Giá trị càng gần $1$ chứng tỏ ngân hàng nằm rất sâu và chặt trong cụm của mình, cách biệt rõ ràng với các cụm khác.
3. **Chỉ số Davies-Bouldin Index ($DB$)**:
   $$DB = \frac{1}{k} \sum_{i=1}^k \max_{j \ne i} \left( \frac{\sigma_i + \sigma_j}{d(c_i, c_j)} \right)$$
   Tỷ số giữa độ phân tán nội cụm và khoảng cách giữa các tâm cụm. **Chỉ số DB càng nhỏ thì phân cụm càng tối ưu** (nội cụm gắn kết, liên cụm tách biệt).

## 3. KẾT QUẢ KHẢO SÁT SỐ CỤM TỐI ƯU (k = 2 ĐẾN k = 6)

![Đồ thị Elbow và Silhouette](figures/fig_13_kmeans_elbow_silhouette.png)

### Bảng So sánh Metric Đánh giá Cụm

| Số cụm ($k$) | WCSS / Inertia | Silhouette (K-Means) | Davies-Bouldin (K-Means) | Silhouette (Ward) | Davies-Bouldin (Ward) | Nhận xét Cấu trúc Cụm |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **k = 2** | 141.25 | **0.2872** | **1.2210** | 0.2872 | 1.2210 | Silhouette cao nhất (phân đôi thô) |
| **k = 3** | 103.21 | **0.2769** | **0.8851** | 0.2769 | 0.8851 | Tối ưu Davies-Bouldin (k nhỏ) |
| **k = 4** | 80.75 | **0.2793** | **0.9024** | 0.2633 | 1.0278 | Cân bằng nghiệp vụ: tách Big 4 & SHB vs Bán lẻ |
| **k = 5** | 65.72 | **0.2643** | **0.8816** | 0.2455 | 0.9381 | Phân mảnh nhỏ |
| **k = 6** | 55.62 | **0.2723** | **0.8127** | 0.2452 | 0.9107 | Phân mảnh nhỏ |

> **Quyết định Học thuật & Đánh giá Trung thực Chất lượng Gom cụm**:
> 1. **Đánh giá mức độ tách cụm (Silhouette Score):** Giá trị Silhouette đạt cao nhất tại $k = 2$ ($0.2872$), đạt $0.2769$ tại $k = 3$ và tăng nhẹ lên **$0.2793$ tại $k = 4$**. Theo chuẩn định lượng của Kaufman & Rousseeuw, ngưỡng $0.25 - 0.50$ cho thấy **cấu trúc phân tách ở mức trung bình–yếu (có vùng chuyển tiếp/chồng lấn ở biên cụm)** — phản ánh đúng bản chất thị trường ngân hàng Việt Nam chuyển dịch liên tục theo quy mô và chiến lược kinh doanh thay vì tách rời hoàn toàn.
> 2. **Cấu hình $k = 3$ (Tối ưu Davies-Bouldin trong nhóm $k$ nhỏ):** Đạt `DB = 0.8851`, WCSS giảm mạnh từ $141.25$ xuống $103.21$, chia hệ thống thành 3 tầng: Dẫn đầu (15 NH), Nhỏ/TB (11 NH), và Ngoại lệ tái cơ cấu (`NVB`).
> 3. **Cấu hình $k = 4$ (Lựa chọn chính vì ý nghĩa nghiệp vụ rõ nét):** Silhouette ($0.2793$) nhỉnh hơn $k = 3$, WCSS giảm tiếp xuống $80.75$, và **tách đôi nhóm dẫn đầu** thành: (A) Cụm Trụ cột Quy mô lớn gồm 3 NHTM Nhà nước niêm yết (`VCB`, `BID`, `CTG` — tập dữ liệu không gồm Agribank) cùng `SHB` ($\rho_{\text{mean}} = 0.41$) và (B) Cụm Tư nhân Bán lẻ Năng động (10 NH: `VPB`, `VIB`, `TCB`, `ACB`, `MBB`, `HDB`, `TPB`, `OCB`, `LPB`, `MSB` với ROA bình quân $2.16\%$, $\rho_{\text{mean}} = 0.84$).

## 4. PHÂN TÍCH THÀNH PHẦN CHÍNH (PCA 2D) VÀ BIPLOT FACTOR LOADINGS

Mô hình PCA giữ lại 2 thành phần chính giải thích tổng cộng **69.49%** phương sai dữ liệu (PC1: **50.98%**, PC2: **18.51%**).

### Bảng Hệ số Tải trọng (Factor Loadings)

| Tên Biến Tài chính & Động học | Hệ số Tải PC1 | Hệ số Tải PC2 | Ý nghĩa Trục Không gian |
|:---|:---:|:---:|:---|
| **SIZE** | -0.3456 | -0.3447 | Đóng góp mạnh vào PC2 |
| **ROA** | -0.4276 | 0.3084 | Đóng góp mạnh vào PC1 |
| **ROE** | -0.4435 | -0.0585 | Đóng góp mạnh vào PC1 |
| **CAR** | -0.1761 | 0.6136 | Đóng góp mạnh vào PC2 |
| **LDR** | -0.3589 | 0.2143 | Đóng góp mạnh vào PC1 |
| **CIR** | 0.4687 | 0.0353 | Đóng góp mạnh vào PC1 |
| **NPL** | 0.3290 | 0.2881 | Đóng góp mạnh vào PC2 |
| **rho_NPL** | 0.1151 | 0.5253 | Đóng góp mạnh vào PC2 |

- **Trục PC1 (Trục Sức khỏe Hoạt động & Quy mô Tổng thể - 50.98% phương sai)**:
  + Mang tải trọng âm mạnh với $ROE$ ($-0.4435$), $ROA$ ($-0.4276$), $LDR$ ($-0.3589$), $SIZE$ ($-0.3456$).
  + Mang tải trọng dương mạnh với $CIR$ ($+0.4687$) và $NPL$ ($+0.3290$).
  + *Ý nghĩa*: Các ngân hàng có tọa độ PC1 càng âm biểu thị quy mô lớn, sinh lời cao, chi phí tối ưu và nợ xấu thấp (như VCB, TCB, MBB, ACB). Ngược lại, tọa độ PC1 dương biểu thị ngân hàng quy mô nhỏ, chi phí vận hành nặng nề và nợ xấu cao (điển hình là NVB).

- **Trục PC2 (Trục Khẩu vị Rủi ro, Đệm vốn & Quán tính Nợ - 18.51% phương sai)**:
  + Mang tải trọng dương vượt trội với $CAR$ ($+0.6136$) và $\rho_{\text{NPL}}$ ($+0.5253$).
  + Mang tải trọng âm với $SIZE$ ($-0.3447$).
  + *Ý nghĩa*: Phản ánh sự đối lập giữa mô hình **Bán lẻ tư nhân** (đệm vốn dày, ROA cao nhưng quán tính nợ xấu cao, tọa độ PC2 dương cao) đối lập với mô hình **Ngân hàng Nhà nước Trụ cột** (quy mô cực lớn, đòn bẩy tài chính cao, tỷ lệ vốn CAR mỏng hơn nhưng khả năng hấp thụ và xóa nợ nội bảng cực nhanh, tọa độ PC2 âm thấp).

## 5. HỒ SƠ ĐẶC TRƯNG TỪNG CỤM NGÂN HÀNG (CLUSTER CENTROID PROFILES - CẤU HÌNH k = 4)

![Biểu đồ PCA và Dendrogram](figures/fig_14_clustering_pca_and_dendrogram.png)

### Bảng Chỉ số Trung bình Thực tế theo 4 Cụm Ngân hàng

| Tên Định danh Cụm (k=4) | Số NH | Tổng Tài sản (Tỷ VNĐ) | ROA (%) | ROE (%) | CAR (%) | LDR (%) | CIR (%) | NPL (%) | Quán tính $\rho$ | Danh sách Ngân hàng Thành viên |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **Cụm 0: Trụ cột Quy mô lớn (Big 4 & SHB)** | 4 | **1,313,929** | **1.21%** | **18.91%** | 6.39% | 93.46% | **32.57%** | **1.60%** | **0.41** | `BID, CTG, SHB, VCB` |
| **Cụm 1: NHTM Quy mô Nhỏ & Trung bình** | 12 | **139,596** | **0.84%** | **10.40%** | 8.48% | 87.21% | **54.24%** | **2.24%** | **0.65** | `ABB, BAB, BVB, EIB, KLB, NAB, PGB, SGB, SSB, STB, VAB, VBB` |
| **Cụm 2: Tư nhân Bán lẻ Năng động & Sinh lời cao** | 10 | **375,697** | **2.16%** | **22.09%** | 10.31% | 93.80% | **38.09%** | **1.99%** | **0.84** | `ACB, HDB, LPB, MBB, MSB, OCB, TCB, TPB, VIB, VPB` |
| **Cụm 3: Ngân hàng Tái cơ cấu (Ngoại lệ NVB)** | 1 | **82,303** | **-0.18%** | **-3.29%** | 5.52% | 66.12% | **82.22%** | **10.72%** | **1.12** | `NVB` |

### 5.1. Phân tích Chi tiết Từng Cụm Ngân hàng

#### Cụm 0: Nhóm Trụ cột Quy mô Khổng lồ (3 Big 4 niêm yết & SHB - 4 ngân hàng)
- **Thành viên**: `BID`, `CTG`, `VCB` (3 NHTM Nhà nước niêm yết, không gồm Agribank) và `SHB` (NHTM tư nhân quy mô lớn có tỷ lệ đòn bẩy và CIR tương đồng).
- **Hồ sơ tài chính**: Tổng tài sản trung bình **1,313,929 Tỷ VNĐ** (chiếm trên $50\%$ tổng quy mô hệ thống). Tỷ lệ sinh lời ổn định (ROA $1.21\%$, ROE $18.91\%$). Hiệu quả chi phí vượt bậc (CIR thấp nhất ngành $32.57\%$ nhờ lợi thế quy mô mạng lưới). Tỷ lệ vốn CSH/TTS (`CAR` proxy) đạt $6.39\%$.
- **Đặc trưng quản trị rủi ro**: Tỷ lệ nợ xấu thấp nhất ngành ($1.60\%$) và **quán tính nợ xấu trung bình thấp** ($\rho = 0.41$). Trong đó `VCB` (`0.6%–1.4%`) và `CTG` (`0.9%–1.9%`) duy trì biên độ NPL cực hẹp nên $\rho$ cá thể rất thấp (giả thuyết nghiệp vụ phù hợp thực tiễn ngành là năng lực trích lập dự phòng và xử lý nợ mạnh, dù file `Data.xlsx` chưa có cột `LLR`).

#### Cụm 2: Nhóm Tư nhân Bán lẻ Năng động & Sinh lời Cao (10 ngân hàng)
- **Thành viên**: `ACB`, `HDB`, `LPB`, `MBB`, `MSB`, `OCB`, `TCB`, `TPB`, `VIB`, `VPB`.
- **Hồ sơ tài chính**: Tổng tài sản trung bình **375,697 Tỷ VNĐ**. **Tỷ suất sinh lời cao nhất toàn hệ thống** (ROA đạt **$2.16\%$**, ROE đạt **$22.09\%$**). Đệm an toàn vốn rất dày (CAR trung bình **$10.31\%$**).
- **Đặc trưng quản trị rủi ro**: Nợ xấu kiểm soát ở mức $1.99\%$. Tuy nhiên, **quán tính nợ xấu rất cao** ($\rho = 0.84$). Do định hướng phân khúc cho vay bán lẻ, thẻ tín dụng, ô tô và bất động sản cá nhân, các khoản nợ quá hạn đòi hỏi nhiều quý để thu hồi, khởi kiện hoặc bán tài sản bảo đảm, khiến nợ xấu tồn lưu dai dẳng trên bảng cân đối kế toán.

#### Cụm 1: Nhóm NHTM Quy mô Nhỏ & Trung bình (12 ngân hàng)
- **Thành viên**: `ABB`, `BAB`, `BVB`, `EIB`, `KLB`, `NAB`, `PGB`, `SGB`, `SSB`, `STB`, `VAB`, `VBB`.
- **Hồ sơ tài chính**: Tổng tài sản khiêm tốn (**139,596 Tỷ VNĐ**). Hiệu quả sinh lời ở mức thấp (ROA $0.84\%$, ROE $10.40\%$). Gánh nặng chi phí vận hành lớn do thiếu lợi thế quy mô (CIR lên tới **$54.24\%$**).
- **Đặc trưng quản trị rủi ro**: Tỷ lệ nợ xấu ở mức $2.24\%$, $\rho = 0.65$. Áp lực trích lập dự phòng ăn mòn phần lớn lợi nhuận thuần.

#### Cụm 3: Nhóm Ngân hàng Tái cơ cấu (Ngoại lệ Anomaly - 1 ngân hàng)
- **Thành viên**: `NVB` (Ngân hàng Quốc dân).
- **Hồ sơ tài chính**: ROA âm ($-0.18\%$), ROE âm ($-3.29\%$), CIR ăn mòn toàn bộ doanh thu ($82.22\%$), đệm vốn CAR mỏng nhất ($5.52\%$).
- **Đặc trưng quản trị rủi ro**: Nợ xấu bùng nổ trung bình **$10.72\%$**, quán tính nợ xấu mang tính bùng nổ ($\rho = 1.12 > 1.0$). Kết quả kiểm chứng của thuật toán DBSCAN ($\epsilon = 2.0$) xác nhận `NVB` là điểm dị biệt (Noise) tách rời khỏi không gian phân cụm chuẩn, đồng thời phân lập các ngân hàng ở biên cực trị quy mô/hiệu quả (`VCB`, `TCB`, `VPB`).

## 6. KHUYẾN NGHỊ QUẢN TRỊ RỦI RO VÀ CHIẾN LƯỢC ĐẦU TƯ

### 6.1. Dành cho Cơ quan Quản lý (NHNN) & Quản trị Ngân hàng
1. **Đối với Cụm Trụ cột Quy mô lớn (Big 4 niêm yết & SHB)**: Cần tạo điều kiện tăng vốn điều lệ thông qua giữ lại lợi nhuận hoặc phát hành cổ phiếu thưởng nhằm nâng dần tỷ lệ vốn chủ sở hữu trên tổng tài sản (`Equity/Assets`, proxy `CAR` hiện ở mức $6.39\%$, thấp hơn mức $10.31\%$ của nhóm tư nhân do đòn bẩy tài sản lớn — lưu ý khác với hệ số CAR chuẩn Basel II tính trên RWA), củng cố bộ đệm vốn dẫn dắt hệ thống.
2. **Đối với Cụm Bán lẻ Tư nhân**: Mặc dù lợi nhuận rất cao nhưng do quán tính nợ xấu cao ($\rho = 0.84$), ngân hàng cần nâng tỷ lệ bao phủ nợ xấu (LLR) trong các năm kinh doanh thuận lợi, tránh việc phân phối toàn bộ lợi nhuận mà thiếu bộ đệm cho chu kỳ suy thoái bán lẻ.
3. **Đối với Cụm NHTM Nhỏ**: Thúc đẩy chiến lược sáp nhập, hợp nhất (M&A) để tối ưu hóa bộ máy, giảm tỷ lệ chi phí CIR từ mức $54\%$ về ngưỡng an toàn dưới $40\%$.

### 6.2. Dành cho Nhà đầu tư Tài chính & Quỹ Đầu tư
- **Chiến lược Phòng thủ - Giá trị**: Phân bổ vào nhóm Big 4 (`VCB`, `CTG`, `BID`) nhờ tính an toàn thanh khoản, chất lượng tài sản nguyên vẹn và năng lực xử lý nợ xấu triệt để.
- **Chiến lược Tăng trưởng Cao (High-Beta Growth)**: Phân bổ vào nhóm Bán lẻ tư nhân hiệu quả cao (`TCB`, `MBB`, `ACB`) khi nền kinh tế bước vào chu kỳ nới lỏng tiền tệ và nhu cầu tín dụng bán lẻ phục hồi mạnh mẽ.

## 7. BÀN GIAO DỮ LIỆU VÀ CẦU NỐI SANG BƯỚC 08

Dữ liệu phân cụm đã được lưu trữ hoàn chỉnh tại `data/processed/vn_banks_clustered_results.csv`. Đây là nền tảng trực tiếp để chuyển sang **Bước 08**:
- Thực hiện Stress Testing (Kiểm định sức chịu đựng rủi ro nợ xấu dưới các kịch bản vĩ mô bất lợi).
- Xuất báo cáo tổng hợp cuối cùng toàn đồ án (5 Chương chuẩn DA - SGU).
- Xây dựng bảng điều khiển tương tác (Interactive Web App) bằng Streamlit.
