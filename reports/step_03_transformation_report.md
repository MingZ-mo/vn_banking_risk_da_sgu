# BÁO CÁO BƯỚC 03: BIẾN ĐỔI DỮ LIỆU, PHÂN TÍCH TƯƠNG QUAN & CHIA TẬP DỮ LIỆU THEO THỜI GIAN

*Dự án: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu (Hồi quy & Chuỗi thời gian) của các NHTM Việt Nam*
*Giáo trình DA - SGU & Quy chuẩn Chống Rò rỉ Dữ liệu (No Data Leakage)*
*Ngày thực hiện: 2026-11-14 | Nguyên tắc: ZERO HALLUCINATION (Trích xuất 100% từ code thực thi)*

---

## 1. Tổng Quan Thực Thi (Execution Summary)

- **Tập tin đầu vào**: `data/processed/clean_data.csv` (và bản đối chứng `vn_banks_cleaned_3sigma_strict.csv`).
- **Tập tin đầu ra**:
  1. `data/processed/vn_banks_transformed_unscaled.csv` (729 dòng $\times$ 26 cột): Dữ liệu nguyên bản để ước lượng hệ số hồi quy thực tế (Unstandardized Beta).
  2. `data/processed/vn_banks_transformed_scaled.csv` (729 dòng $\times$ 26 cột): Dữ liệu chuẩn hóa bằng `StandardScaler` (chỉ fit trên Train) để so sánh độ quan trọng tương đối của các biến (|Beta|).
  3. `reports/figures/fig_04_correlation_heatmap.png`: Ma trận tương quan Pearson có kiểm định $p < 0.05$.
  4. `reports/figures/fig_05_scatter_plots_X_vs_Y.png`: Lưới biểu đồ phân tán và đường hồi quy tuyến tính.
- **Nội dung kỹ thuật đã hoàn thành**:
  + Phân tích tương quan Pearson và kiểm định giả thuyết $H_0: r = 0$ cho 12 biến độc lập.
  + Rời rạc hóa biến NPL thành 3 nhóm rủi ro chuẩn NHNN và SIZE thành 3 nhóm quy mô.
  + Mã hóa One-Hot biến chu kỳ kinh tế `Macro_Regime` (drop_first=True tránh bẫy biến giả).
  + Chia tập dữ liệu Train-Val-Test theo mốc thời gian chống rò rỉ (567 - 81 - 81 bản ghi).

## 2. Bảng Hệ Số Tương Quan Pearson & Kiểm Định Giả Thuyết Tuyến Tính

Kiểm định giả thuyết tuyến tính đơn biến giữa từng yếu tố $X_k$ và Tỷ lệ nợ xấu kỳ kế tiếp ($Y_{i, t+1} = \text{Target\_NPL\_next}$):
- **Giả thuyết không ($H_0$)**: $r = 0$ (Không có tương quan tuyến tính).
- **Giả thuyết đối ($H_1$)**: $r \neq 0$ (Có tương quan tuyến tính).
- **Quy tắc quyết định**: Với mức ý nghĩa $\alpha = 0.05$, nếu $p\text{-value} < 0.05$, bác bỏ $H_0$.

| Biến độc lập (X_k)   |   Hệ số tương quan (r) |   P-value | Chiều tương quan   | Độ mạnh (|r|)   | Kết luận kiểm định (alpha=0.05)   |
|:---------------------|-----------------------:|----------:|:-------------------|:----------------|:----------------------------------|
| NPL                  |                 0.9614 |    0      | Thuận (+)          | Rất mạnh        | Bác bỏ H0 (Có ý nghĩa)            |
| NPL_lag1             |                 0.9018 |    0      | Thuận (+)          | Rất mạnh        | Bác bỏ H0 (Có ý nghĩa)            |
| ROA                  |                -0.2658 |    0      | Nghịch (-)         | Yếu             | Bác bỏ H0 (Có ý nghĩa)            |
| ROE                  |                -0.3622 |    0      | Nghịch (-)         | Vừa phải        | Bác bỏ H0 (Có ý nghĩa)            |
| CAR                  |                -0.052  |    0.161  | Nghịch (-)         | Yếu             | Chấp nhận H0 (Không có ý nghĩa)   |
| LDR                  |                -0.1674 |    0      | Nghịch (-)         | Yếu             | Bác bỏ H0 (Có ý nghĩa)            |
| CIR                  |                 0.4389 |    0      | Thuận (+)          | Vừa phải        | Bác bỏ H0 (Có ý nghĩa)            |
| SIZE                 |                -0.175  |    0      | Nghịch (-)         | Yếu             | Bác bỏ H0 (Có ý nghĩa)            |
| Credit_Growth        |                 0.0377 |    0.3096 | Thuận (+)          | Yếu             | Chấp nhận H0 (Không có ý nghĩa)   |
| GDP                  |                 0.0297 |    0.4233 | Thuận (+)          | Yếu             | Chấp nhận H0 (Không có ý nghĩa)   |
| CPI                  |                 0.0995 |    0.0072 | Thuận (+)          | Yếu             | Bác bỏ H0 (Có ý nghĩa)            |
| TUI                  |                 0.1608 |    0      | Thuận (+)          | Yếu             | Bác bỏ H0 (Có ý nghĩa)            |

### 2.1. Diễn giải ý nghĩa kinh tế & thống kê:
1. **`NPL` ($r = 0.9614$, $p \approx 0.000$) và `NPL_lag1` ($r = 0.9018$, $p \approx 0.000$)**:
   - Có mối liên hệ tương quan thuận rất mạnh và có ý nghĩa thống kê cao nhất.
   - Điều này khẳng định **tính quán tính (Persistence)** cực lớn của nợ xấu trong hệ thống ngân hàng: các khoản nợ xấu cần nhiều quý để xử lý, do đó nợ xấu hiện tại là biến dự báo hàng đầu cho nợ xấu kỳ kế tiếp.
2. **`ROE` ($r = -0.3622$, $p < 10^{-23}$) và `ROA` ($r = -0.2658$, $p < 10^{-12}$)**:
   - Có tương quan nghịch có ý nghĩa thống kê. Ngân hàng có năng lực sinh lời cao thường có quy trình thẩm định tín dụng chặt chẽ hơn và có đủ nguồn lực để trích lập dự phòng, từ đó tỷ lệ nợ xấu kỳ tới thấp hơn.
3. **`CIR` ($r = +0.4389$, $p < 10^{-34}$)**:
   - Tương quan thuận ở mức vừa phải. Tỷ lệ chi phí hoạt động trên thu nhập cao thường đồng hành với hiệu quả quản trị kém và công nghệ kiểm soát rủi ro yếu, đi kèm rủi ro nợ xấu gia tăng.
4. **`TUI` ($r = +0.1608$, $p < 0.001$) và `CPI` ($r = +0.0995$, $p < 0.01$)**:
   - Tương quan thuận có ý nghĩa thống kê. Khi truyền thông phản ánh mức độ bất định kinh tế gia tăng hoặc áp lực lạm phát cao, nợ xấu hệ thống có xu hướng tăng theo.

## 3. Cảnh Báo Sớm Về Đa Cộng Tuyến (Multicollinearity Early Warning)

Khi kiểm tra ma trận tương quan chéo giữa các biến độc lập, phát hiện một số cặp biến có hệ số $|r| > 0.6$:
- **`NPL` vs `NPL_lag1` ($r = 0.9622$)**: Tương quan chéo rất cao. Khi đưa đồng thời cả 2 biến vào mô hình OLS có thể gây hiện tượng đa cộng tuyến nghiêm trọng. *Đề xuất giải pháp*: Bước 04 sẽ dùng chọn biến Stepwise hoặc mô hình điều chuẩn Ridge/Lasso.
- **`ROA` vs `ROE` ($r = 0.8419$)**: Cùng đo lường hiệu quả sinh lời. *Đề xuất*: Ưu tiên giữ ROA (hoặc ROE) dựa trên p-value và VIF.
- **`ROA` vs `CIR` ($r = -0.6767$)** và **`ROE` vs `CIR` ($r = -0.6573$)**: Chi phí ăn mòn lợi nhuận.
- **`CIR` vs `SIZE` ($r = -0.6307$)**: Ngân hàng quy mô lớn có lợi thế kinh tế nhờ quy mô nên CIR thấp hơn rõ rệt.

## 4. Kết Quả Rời Rạc Hóa Dữ Liệu (Discretization & Crosstab)

### 4.1. Phân nhóm rủi ro NPL theo chuẩn Ngân hàng Nhà nước:
- **An toàn ($< 1.5\%$)**: 253 quan sát (34.7%). ROA trung bình $1.61\%$, ROE trung bình $19.08\%$.
- **Cần chú ý ($1.5\% - 3.0\%$)**: 374 quan sát (51.3%). ROA trung bình $1.22\%$, ROE trung bình $14.52\%$.
- **Rủi ro cao ($> 3.0\%$)**: 102 quan sát (14.0%). ROA trung bình $1.14\%$, ROE trung bình $9.75\%$, LDR bình quân lên tới $92.62\%$.

### 4.2. Bảng thống kê chéo Quy mô Ngân hàng vs Mức độ Rủi ro:

| Size_Group    |   An_Toan (<1.5%) |   Can_Chu_Y (1.5%-3%) |   Rui_Ro_Cao (>3%) |   Tổng |
|:--------------|------------------:|----------------------:|-------------------:|-------:|
| Ngan_Hang_Nho |                47 |                   151 |                 45 |    243 |
| Ngan_Hang_Vua |                79 |                   137 |                 27 |    243 |
| Ngan_Hang_Lon |               127 |                    86 |                 30 |    243 |
| Tổng          |               253 |                   374 |                102 |    729 |

> [!NOTE]
> **Insight quan trọng cho Newbie**: Có hơn một nửa (127/243 = 52.3%) số quan sát của nhóm Ngân hàng Lớn duy trì nợ xấu ở mức An toàn (<1.5%), trong khi nhóm Ngân hàng Nhỏ chỉ có 19.3% quan sát đạt ngưỡng an toàn và có tới 45 quan sát thuộc nhóm Rủi ro cao (>3.0%). Điều này chứng minh lợi thế quản trị rủi ro vượt trội của các ngân hàng quy mô lớn.

## 5. Phân Chia Tập Dữ Liệu Theo Thời Gian & Chuẩn Hóa Thang Đo

### 5.1. Phân chia mốc thời gian chống rò rỉ dữ liệu (No Data Leakage):
| Tập Dữ Liệu | Khoảng Thời Gian | Số Quý | Số Quan Sát | Tỷ Lệ Mẫu | Mục Đích Sử Dụng |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Tập Train (Huấn luyện)** | `2018Q2` – `2023Q2` | 21 quý | **567** | 77.8% | Ước lượng trọng số mô hình OLS, Ridge, Random Forest |
| **Tập Validation (Kiểm định)** | `2023Q3` – `2024Q1` | 3 quý | **81** | 11.1% | Tinh chỉnh siêu tham số và chọn mô hình tối ưu |
| **Tập Test (Kiểm thử tương lai)** | `2024Q2` – `2024Q4` | 3 quý | **81** | 11.1% | Đánh giá độc lập khả năng dự báo ngoài mẫu |

### 5.2. Chuẩn hóa StandardScaler:
- Bộ chuẩn hóa `StandardScaler` được `.fit()` **DUY NHẤT TRÊN TẬP TRAIN** và dùng `.transform()` áp dụng đồng nhất lên tập Validation và Test.
- Biến mục tiêu `Target_NPL_next` được giữ nguyên đơn vị gốc (tỷ lệ thập phân) để sai số dự báo MAE, RMSE mang ý nghĩa kinh tế trực quan.

## 6. Kết Quả Tự Kiểm Thử (Self-Test Log)

| STT | Lệnh Kiểm Thử Tự Động (Assert) | Kỳ Vọng | Kết Quả Thực Tế |
| :---: | :--- | :--- | :---: |
| 1 | `max(Train) < min(Val) < min(Test)` | Không rò rỉ tương lai | **PASS (2023Q2 < 2023Q3 < 2024Q2)** |
| 2 | `abs(mean_train) < 1e-5` | Chuẩn hóa Mean = 0 | **PASS (Max: 4.23e-15)** |
| 3 | `abs(std_train - 1.0) < 1e-2` | Chuẩn hóa Std = 1 | **PASS (Max: 0.00)** |
| 4 | `all(is_numeric)` | 100% biến mô hình là số | **PASS (15/15 biến số)** |
| 5 | `null_count == 0` | Không có giá trị thiếu | **PASS (0 nulls)** |

## 7. Điểm Dừng Xin Ý Kiến Bạn Trước Khi Sang Bước 04 (Mandatory Checkpoint)

Tại Bước 04 (Xây dựng Mô hình Hồi quy Tuyến tính OLS, Ridge, Lasso và Machine Learning):
Do phát hiện tương quan chéo rất cao giữa `ROA` & `ROE` ($r = 0.84$) và giữa `NPL` & `NPL_lag1` ($r = 0.96$):
1. **Về việc xử lý cặp `(ROA, ROE)`**: Bạn đồng ý ưu tiên đưa `ROA` vào mô hình OLS cơ sở trước (do ROA đại diện cho sinh lời trên toàn bộ tài sản cho vay), hay muốn chạy thuật toán chọn biến tự động (Stepwise / AIC / BIC) để máy tự quyết định?
2. **Về việc xử lý cặp `(NPL, NPL_lag1)`**: Bạn đồng ý giữ `NPL` cho mô hình hồi quy đa biến tĩnh, và dùng `NPL_lag1` chuyên biệt cho mô hình Tự hồi quy chuỗi thời gian AR(1) ở Bước 06 để tránh đa cộng tuyến cực đoan chứ?