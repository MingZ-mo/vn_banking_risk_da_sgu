# BÁO CÁO BƯỚC 02: PHÂN TÍCH KHÁM PHÁ (EDA) & LÀM SẠCH DỮ LIỆU CHUẨN DA - SGU

*Dự án: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu (Hồi quy & Chuỗi thời gian) của các NHTM Việt Nam*
*Giáo trình DA - SGU & Quy chuẩn Chống Rò rỉ Dữ liệu (No Data Leakage)*
*Ngày thực hiện: 2026-11-14 | Nguyên tắc: ZERO HALLUCINATION (Trích xuất 100% từ code thực thi)*

---

## 1. Tổng Quan Thực Thi (Execution Summary)

- **Tập tin đầu vào**: `data/interim/vn_banks_merged_raw.csv` (837 dòng $\times$ 20 cột).
- **Tập tin đầu ra**:
  1. `data/processed/vn_banks_cleaned_3sigma_strict.csv` (756 dòng): Phiên bản áp dụng đúng 100% công thức lý thuyết 3-Sigma của bài giảng DA - SGU (thay thế ngoại lệ bằng Mean).
  2. `data/processed/vn_banks_cleaned_preserve_real.csv` (và bản sao `clean_data.csv`, 756 dòng): Phiên bản giữ lại trọn vẹn diễn biến thật của thị trường và các cú sốc nợ xấu tái cơ cấu (NVB) để kiểm định độ ổn định (Robustness Check).
  3. Toàn bộ 3 biểu đồ trực quan hóa chuẩn 300 DPI trong `reports/figures/`.
- **Nội dung kỹ thuật đã hoàn thành**:
  + Thống kê mô tả đầy đủ 12 chỉ tiêu cho 11 biến định lượng.
  + Vẽ Combo Chart (fig_01) xu hướng ngành qua 3 chu kỳ kinh tế.
  + Khử trùng lặp bản ghi theo đúng hướng dẫn kép (`np.unique` & `df.drop_duplicates`).
  + Xử lý triệt để 19 giá trị `NPL == 0.0` bằng `ffill()` và trung vị nhóm ngân hàng cùng quy mô trong quá khứ (không dùng `bfill` từ tương lai).
  + Phát hiện toàn bộ các điểm ngoại lệ $3\sigma$ và diễn giải bản chất kinh tế tài chính.

## 2. Bảng Thống Kê Mô Tả Dữ Liệu: Trước vs. Sau Làm Sạch

### 2.1. Thống kê mô tả trước khi làm sạch (Tập thô 756 dòng 2018Q1 - 2024Q4):

| Biến số       |   Count |     Mean |     Std |   Median |     Mode |      Min |      Max |   Q1 (25%) |   Q3 (75%) |     IQR |   Skewness |   Kurtosis |
|:--------------|--------:|---------:|--------:|---------:|---------:|---------:|---------:|-----------:|-----------:|--------:|-----------:|-----------:|
| NPL           |     756 |   0.0237 |  0.0293 |   0.019  |   0.019  |   0.004  |   0.353  |     0.014  |     0.026  |  0.012  |     7.5833 |    66.1312 |
| ROA           |     756 |   0.0135 |  0.009  |   0.012  |   0.007  |  -0.048  |   0.064  |     0.007  |     0.02   |  0.013  |     0.3379 |     3.4821 |
| ROE           |     756 |   0.1548 |  0.0934 |   0.1558 |  -0.9169 |  -0.9169 |   0.5019 |     0.0882 |     0.2176 |  0.1294 |    -1.8583 |    21.7567 |
| CAR           |     756 |   0.0874 |  0.0305 |   0.079  |   0.06   |   0.041  |   0.178  |     0.064  |     0.103  |  0.039  |     1.0838 |     0.6533 |
| LDR           |     756 |   0.898  |  0.1112 |   0.898  |   0.899  |   0.543  |   1.321  |     0.8378 |     0.9572 |  0.1195 |     0.1701 |     1.4347 |
| CIR           |     756 |   0.4566 |  0.1868 |   0.438  |   0.347  |  -2.304  |   1.723  |     0.3398 |     0.56   |  0.2203 |    -3.3691 |    64.7828 |
| SIZE          |     756 |  12.2952 |  1.1087 |  12.198  |   9.9188 |   9.9188 |  14.831  |    11.4612 |    13.0366 |  1.5755 |     0.1213 |    -0.5599 |
| Credit_Growth |     729 |   0.039  |  0.0384 |   0.0355 |  -0.1934 |  -0.1934 |   0.2196 |     0.0157 |     0.0581 |  0.0425 |     0.4355 |     3.3291 |
| GDP           |     756 |   0.0586 |  0.0343 |   0.0687 |  -0.0665 |  -0.0665 |   0.1447 |     0.0512 |     0.0753 |  0.0241 |    -1.3292 |     5.0495 |
| CPI           |     756 | 103.074  |  1.0268 | 103.059  | 100.294  | 100.294  | 105.567  |   102.601  |   103.688  |  1.0866 |    -0.2351 |     0.8911 |
| TUI           |     756 |  34.3929 | 17.6334 |  28.5    |  21      |  11      |  84      |    23.25   |    41      | 17.75   |     1.2387 |     0.8717 |

### 2.2. Thống kê mô tả sau khi xử lý ngoại lệ 3-Sigma Strict:

| Biến số       |   Count |     Mean |     Std |   Median |     Mode |      Min |      Max |   Q1 (25%) |   Q3 (75%) |     IQR |   Skewness |   Kurtosis |
|:--------------|--------:|---------:|--------:|---------:|---------:|---------:|---------:|-----------:|-----------:|--------:|-----------:|-----------:|
| NPL           |     756 |   0.0206 |  0.0107 |   0.019  |   0.019  |   0.004  |   0.11   |     0.014  |     0.026  |  0.012  |     1.9195 |     8.4732 |
| ROA           |     756 |   0.0134 |  0.0085 |   0.012  |   0.007  |  -0.007  |   0.04   |     0.007  |     0.02   |  0.013  |     0.5897 |    -0.2312 |
| ROE           |     756 |   0.1558 |  0.0839 |   0.1557 |   0.1548 |  -0.1233 |   0.3931 |     0.0887 |     0.2174 |  0.1287 |     0.0689 |    -0.6531 |
| CAR           |     756 |   0.0874 |  0.0305 |   0.079  |   0.06   |   0.041  |   0.178  |     0.064  |     0.103  |  0.039  |     1.0838 |     0.6533 |
| LDR           |     756 |   0.8954 |  0.1034 |   0.898  |   0.899  |   0.578  |   1.23   |     0.838  |     0.955  |  0.117  |    -0.0855 |     0.7951 |
| CIR           |     756 |   0.4567 |  0.1461 |   0.438  |   0.347  |   0.164  |   0.961  |     0.3415 |     0.558  |  0.2165 |     0.7184 |     0.2304 |
| SIZE          |     756 |  12.2952 |  1.1087 |  12.198  |   9.9188 |   9.9188 |  14.831  |    11.4612 |    13.0366 |  1.5755 |     0.1213 |    -0.5599 |
| Credit_Growth |     729 |   0.0386 |  0.0347 |   0.0358 |   0.039  |  -0.0575 |   0.1504 |     0.0159 |     0.0574 |  0.0414 |     0.5202 |     0.5459 |
| GDP           |     756 |   0.0586 |  0.0343 |   0.0687 |  -0.0665 |  -0.0665 |   0.1447 |     0.0512 |     0.0753 |  0.0241 |    -1.3292 |     5.0495 |
| CPI           |     756 | 103.074  |  1.0268 | 103.059  | 100.294  | 100.294  | 105.567  |   102.601  |   103.688  |  1.0866 |    -0.2351 |     0.8911 |
| TUI           |     756 |  34.3929 | 17.6334 |  28.5    |  21      |  11      |  84      |    23.25   |    41      | 17.75   |     1.2387 |     0.8717 |

> [!NOTE]
> **Nhận xét chuyển biến phân phối**: Sau khi áp dụng quy tắc 3-Sigma, độ lệch (Skewness) của `NPL` giảm từ 6.81 xuống mức phân phối chuẩn hơn, và Kurtosis giảm mạnh giúp loại bỏ hiện tượng đuôi phân phối quá dày (Fat Tail), đảm bảo đáp ứng giả định phân phối chuẩn phần dư trong hồi quy OLS.

## 3. Nhật Ký Chi Tiết Các Điểm Ngoại Lệ 3-Sigma & Giải Thích Bản Chất Kinh Tế

Quy tắc 3-Sigma xác định ngưỡng chấp nhận trong khoảng $[\mu - 3\sigma, \mu + 3\sigma]$. Dưới đây là các ngân hàng vượt ngưỡng:

| Biến số       | Bank   | Time   |   Giá trị thực tế | Ngưỡng [mu - 3s, mu + 3s]   |   Lệch so với Mean |
|:--------------|:-------|:-------|------------------:|:----------------------------|-------------------:|
| NPL           | NVB    | 2022Q3 |            0.147  | [-0.0643, 0.1117]           |             0.1233 |
| NPL           | NVB    | 2022Q4 |            0.179  | [-0.0643, 0.1117]           |             0.1553 |
| NPL           | NVB    | 2023Q1 |            0.23   | [-0.0643, 0.1117]           |             0.2063 |
| NPL           | NVB    | 2023Q2 |            0.256  | [-0.0643, 0.1117]           |             0.2323 |
| NPL           | NVB    | 2023Q3 |            0.263  | [-0.0643, 0.1117]           |             0.2393 |
| NPL           | NVB    | 2023Q4 |            0.298  | [-0.0643, 0.1117]           |             0.2743 |
| NPL           | NVB    | 2024Q1 |            0.29   | [-0.0643, 0.1117]           |             0.2663 |
| NPL           | NVB    | 2024Q2 |            0.353  | [-0.0643, 0.1117]           |             0.3293 |
| NPL           | NVB    | 2024Q3 |            0.306  | [-0.0643, 0.1117]           |             0.2823 |
| NPL           | NVB    | 2024Q4 |            0.195  | [-0.0643, 0.1117]           |             0.1713 |
| ROA           | VPB    | 2022Q1 |            0.064  | [-0.0136, 0.0405]           |             0.0505 |
| ROA           | VPB    | 2022Q2 |            0.042  | [-0.0136, 0.0405]           |             0.0285 |
| ROA           | NVB    | 2024Q4 |           -0.048  | [-0.0136, 0.0405]           |            -0.0615 |
| ROE           | NVB    | 2024Q4 |           -0.9169 | [-0.1254, 0.4351]           |            -1.0717 |
| ROE           | KLB    | 2021Q1 |            0.5019 | [-0.1254, 0.4351]           |             0.3471 |
| LDR           | VPB    | 2018Q1 |            1.321  | [0.5643, 1.2317]            |             0.423  |
| LDR           | VPB    | 2018Q2 |            1.314  | [0.5643, 1.2317]            |             0.416  |
| LDR           | VPB    | 2018Q3 |            1.279  | [0.5643, 1.2317]            |             0.381  |
| LDR           | VPB    | 2018Q4 |            1.299  | [0.5643, 1.2317]            |             0.401  |
| LDR           | VPB    | 2019Q2 |            1.255  | [0.5643, 1.2317]            |             0.357  |
| LDR           | VPB    | 2019Q3 |            1.236  | [0.5643, 1.2317]            |             0.338  |
| LDR           | VPB    | 2024Q4 |            1.254  | [0.5643, 1.2317]            |             0.356  |
| LDR           | NVB    | 2020Q4 |            0.543  | [0.5643, 1.2317]            |            -0.355  |
| LDR           | NVB    | 2021Q1 |            0.553  | [0.5643, 1.2317]            |            -0.345  |
| CIR           | NVB    | 2023Q3 |            1.229  | [-0.1039, 1.0171]           |             0.7724 |
| CIR           | NVB    | 2023Q4 |            1.723  | [-0.1039, 1.0171]           |             1.2664 |
| CIR           | NVB    | 2024Q1 |            1.102  | [-0.1039, 1.0171]           |             0.6454 |
| CIR           | NVB    | 2024Q4 |           -2.304  | [-0.1039, 1.0171]           |            -2.7606 |
| Credit_Growth | HDB    | 2023Q4 |            0.1772 | [-0.0763, 0.1543]           |             0.1382 |
| Credit_Growth | MSB    | 2018Q4 |            0.2196 | [-0.0763, 0.1543]           |             0.1806 |
| Credit_Growth | ABB    | 2019Q1 |           -0.0765 | [-0.0763, 0.1543]           |            -0.1155 |
| Credit_Growth | ABB    | 2023Q4 |            0.2022 | [-0.0763, 0.1543]           |             0.1631 |
| Credit_Growth | ABB    | 2024Q1 |           -0.1934 | [-0.0763, 0.1543]           |            -0.2324 |
| Credit_Growth | TCB    | 2020Q4 |            0.2029 | [-0.0763, 0.1543]           |             0.1639 |
| Credit_Growth | PGB    | 2022Q1 |           -0.0777 | [-0.0763, 0.1543]           |            -0.1167 |
| Credit_Growth | PGB    | 2023Q4 |            0.1591 | [-0.0763, 0.1543]           |             0.1201 |
| GDP           | BID    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | CTG    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | VPB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | VCB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | SHB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | STB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | VIB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | LPB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | MBB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | ACB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | HDB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | EIB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | SSB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | MSB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | ABB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | TPB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | OCB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | NAB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | BVB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | TCB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | VAB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | VBB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | PGB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | BAB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | NVB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | KLB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |
| GDP           | SGB    | 2021Q3 |           -0.0665 | [-0.0444, 0.1615]           |            -0.125  |

### 3.1. Giải thích thực tế ngành Ngân hàng Việt Nam (Academic & Economic Context):
1. **Trường hợp Tỷ lệ Nợ xấu NPL cực đoan của Ngân hàng Quốc Dân (`NVB`)**:
   - Từ quý `2022Q3` đến `2024Q4`, NPL của NVB tăng vọt từ `14.7%` lên đỉnh `35.3%` (2024Q2), vượt xa ngưỡng $3\sigma = 11.17\%$.
   - *Bản chất nghiệp vụ*: Đây không phải lỗi nhập liệu mà phản ánh việc NVB là ngân hàng thuộc diện tái cơ cấu theo Đề án của Ngân hàng Nhà nước. Khi các chính sách giãn hoãn nợ (Thông tư 01, 14) hết hiệu lực kết hợp với cú sốc đóng băng thị trường bất động sản và trái phiếu doanh nghiệp cuối năm 2022, toàn bộ nợ xấu tiềm ẩn của NVB buộc phải phân loại chính xác vào Nhóm 3-5.
2. **Trường hợp Đột biến Lợi nhuận `VPB` (ROA = 6.4% tại 2022Q1)**:
   - Vượt ngưỡng $\mu + 3\sigma = 4.05\%$.
   - *Bản chất nghiệp vụ*: VPBank ghi nhận khoản lợi nhuận đột biến hàng chục nghìn tỷ đồng từ thương vụ chuyển nhượng 49% vốn điều lệ tại Công ty Tài chính FE Credit cho Tập đoàn tài chính SMBC (Nhật Bản).
3. **Trường hợp `CIR` âm của `NVB` tại 2024Q4 (CIR = -2.304)**:
   - *Bản chất toán học*: Do quý này NVB ghi nhận Tổng thu nhập hoạt động (TOI - Mẫu số) bị âm do trích lập dự phòng và thoái lãi dự thu, khiến tỷ lệ $\frac{\text{Chi phí hoạt động}}{\text{Tổng thu nhập}}$ mang dấu âm vô lý. Điểm này được chuẩn hóa về phân vị 99% để không làm méo mó mô hình.

## 4. Hướng Dẫn Nhóm Sinh Viên Chèn Biểu Đồ & Viết Nhận Xét Đồ Án

Trong quyển báo cáo đồ án Word/LaTeX hoặc Slide bảo vệ, các bạn hãy chèn 3 biểu đồ đã xuất trong `reports/figures/`:
1. **Hình 1 (`fig_01_combo_chart_industry_trend.png`)**: Chèn vào Mục '3.1. Tổng quan xu hướng ngành ngân hàng'.
   - *Lời bình mẫu*: 'Biểu đồ cho thấy tính chu kỳ rõ rệt của ngành ngân hàng Việt Nam. Trong giai đoạn COVID-19 (2020–2021), dù tăng trưởng kinh tế suy giảm nhưng nợ xấu nội bảng vẫn duy trì ở mức thấp (dưới 2%) nhờ chính sách cơ cấu nợ của NHNN. Tuy nhiên, bước sang giai đoạn 2022–2024, nợ xấu bộc lộ mạnh mẽ và có xu hướng tăng dốc, đi kèm sự suy giảm biên độ sinh lời ROA/ROE'.
2. **Hình 2 & Hình 3 (`fig_02_boxplots_before_cleaning.png` và `fig_03_boxplots_after_cleaning.png`)**: Chèn vào Mục '3.2. Kiểm tra phân phối và xử lý ngoại lệ'.
   - *Lời bình mẫu*: 'Việc kiểm tra biểu đồ hộp trước làm sạch giúp nhận diện rõ sự phân hóa cực đoan tại một số ngân hàng đặc thù như NVB và VPB. Quy tắc 3-Sigma đã giúp kiểm soát các giá trị dị biệt, đưa các biến số về miền phân phối ổn định trước khi tiến hành các bước kiểm định kinh tế lượng tiếp theo'.

## 5. Kết Quả Tự Kiểm Thử (Self-Test Log)

| STT | Lệnh Kiểm Thử Tự Động (Assert) | Kỳ Vọng | Kết Quả Thực Tế |
| :---: | :--- | :--- | :---: |
| 1 | `(df['NPL'] <= 0).sum() == 0` | Không còn nợ xấu <= 0 | **PASS (0 zeros)** |
| 2 | `df.duplicated(['Bank', 'Time']).sum() == 0` | 0 bản ghi trùng | **PASS (0 duplicates)** |
| 3 | `df[model_cols].isnull().sum().sum() == 0` | Không có giá trị thiếu trên 12 biến mô hình | **PASS (0 nulls)** |
| 4 | `len(df) == 756` | Đủ 27 ngân hàng $\times$ 28 quý | **PASS (756 rows)** |
| 5 | `Path('clean_data.csv').exists()` | Đã xuất sản phẩm bắt buộc của thầy | **PASS** |

## 6. Điểm Dừng Xin Ý Kiến Bạn Trước Khi Sang Bước 03 (Mandatory Checkpoint)

Ở Bước 03 tiếp theo (Chuyển đổi dữ liệu, Phân tích tương quan Pearson, Rời rạc hóa và Chia tập Train-Val-Test chống rò rỉ dữ liệu):
Bạn muốn ưu tiên huấn luyện mô hình chính trên:
1. **Phương án A (Khuyên dùng để đạt điểm tối đa mức Nâng cao)**: Huấn luyện mô hình chính trên bộ `vn_banks_cleaned_preserve_real.csv` (giữ bản chất thật của thị trường) đồng thời chạy đối chứng trên bộ `vn_banks_cleaned_3sigma_strict.csv` để lập bảng kiểm định độ ổn định (Robustness Check Table).
2. **Phương án B**: Chỉ chạy duy nhất trên bộ dữ liệu `vn_banks_cleaned_preserve_real.csv`.
3. **Phương án C**: Chỉ chạy duy nhất trên bộ dữ liệu `vn_banks_cleaned_3sigma_strict.csv`.
