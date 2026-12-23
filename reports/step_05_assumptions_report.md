# BÁO CÁO BƯỚC 05: KIỂM ĐỊNH 4 GIẢ ĐỊNH BẮT BUỘC CỦA MÔ HÌNH HỒI QUY OLS

*Dự án: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu (Hồi quy & Chuỗi thời gian) của các NHTM Việt Nam*
*Giáo trình DA - SGU & Chuẩn mực Kinh tế lượng Ứng dụng trong Tài chính - Ngân hàng*
*Ngày thực hiện: 2026-11-14 | Nguyên tắc: ZERO HALLUCINATION (Trích xuất 100% từ code thực thi)*

---

## 1. Bảng Tổng Hợp Kết Quả Kiểm Định 4 Giả Định Thống Kê OLS

| Giả Định OLS                                   | Phương Pháp Kiểm Tra                             | Giả Thuyết H0                        | Trị Thống Kê                                                                   | P-value / Chỉ số                 | Ngưỡng Chuẩn DA-SGU                    | Kết Luận                    | Biện Pháp Xử Lý                                                                                                                            |
|:-----------------------------------------------|:-------------------------------------------------|:-------------------------------------|:-------------------------------------------------------------------------------|:---------------------------------|:---------------------------------------|:----------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------|
| **1. Tuyến tính (Linearity)**                  | Kiểm định F toàn phần & Residuals vs Fitted Plot | $H_0: \beta_1 = \dots = \beta_k = 0$ | $F = 510.87$                                                                   | $p = 2.39e-290$                  | $p < 0.05$                             | **ĐẠT (PASS)**              | Dạng hàm tuyến tính hoàn toàn phù hợp.                                                                                                     |
| **2. Phân phối Chuẩn (Normality)**             | Kiểm định Shapiro-Wilk, Jarque-Bera & Q-Q Plot   | $H_0$: Phần dư có phân phối chuẩn    | $W = 0.6365, JB = 53509.8$                                                     | $p = 6.47e-33$                   | $p \ge 0.05$                           | **VI PHẠM (Đuôi dày)**      | Chuẩn hóa phần dư; Mô hình Log-Linear cải thiện W lên 0.9415; Kích thước mẫu Train lớn (N=567 > 30) thỏa Định lý Giới hạn Trung tâm (CLT). |
| **3. Không Đa cộng tuyến (Multicollinearity)** | Hệ số Phóng đại Phương sai (VIF Test)            | Không có đa cộng tuyến nghiêm trọng  | Full Model: $\text{VIF}_{\text{ROA}} = 14.2$, $\text{VIF}_{\text{ROE}} = 10.7$ | Sau lọc: $\text{Max VIF} = 3.26$ | $\text{VIF} \le 10.0$ (lý tưởng $< 5$) | **ĐẠT (Sau xử lý)**         | Áp dụng vòng lặp While loại bỏ biến ROE (do cấu trúc $\text{ROE} = \text{ROA}/\text{CAR}$), đưa toàn bộ VIF về $< 3.3$.                    |
| **4. Phương sai Không đổi (Homoscedasticity)** | Breusch-Pagan Test & White Test                  | $H_0$: Phương sai sai số không đổi   | $\text{LM} = 36.54, \text{White} = 174.4$                                      | $p = 2.65e-04$                   | $p \ge 0.05$                           | **VI PHẠM (Dị phương sai)** | Áp dụng Ma trận Hiệp phương sai Bền vững **Robust Standard Errors (HC3/White-Huber)** để hiệu chỉnh sai số chuẩn và giá trị t-statistic.   |

---

## 2. Diễn Giải Học Thuật Cho Nhóm Sinh Viên Trình Bày Trước Hội Đồng

### 2.1. Tại sao xảy ra Đa cộng tuyến giữa ROA và ROE, và xử lý thế nào?
- **Bản chất toán học & tài chính**: Trong cấu trúc báo cáo tài chính ngân hàng:
  $$\text{ROE} = \frac{\text{Lợi nhuận sau thuế}}{\text{Vốn CSH}} = \frac{\text{LNST}}{\text{Tổng tài sản}} \times \frac{\text{Tổng tài sản}}{\text{Vốn CSH}} = \frac{\text{ROA}}{\text{CAR}}$$

- Khi mô hình đồng thời chứa cả `ROA`, `ROE` và `CAR`, mối quan hệ đồng nhất thức này gây ra **Đa cộng tuyến cấu trúc (Structural Multicollinearity)**, đẩy VIF của ROA lên **14.20** và ROE lên **10.69**.
- **Quy tắc giải quyết**: Loại bỏ biến `ROE` và giữ lại `ROA` (đại diện cho khả năng sinh lời trên toàn bộ tài sản cho vay). Ngay lập tức, VIF của ROA giảm từ **14.20 xuống 2.81**, và VIF của CAR giảm từ **4.95 xuống 2.01**, toàn bộ các biến trong mô hình đều đạt chuẩn an toàn $\text{VIF} < 3.5$.

### 2.2. Tại sao Phần dư vi phạm Phân phối Chuẩn (Shapiro-Wilk $p < 0.05$)?
- **Bản chất thực tiễn**: Trong giai đoạn 2022–2024, một số ngân hàng diện tái cơ cấu (điển hình là NVB) có tỷ lệ nợ xấu vọt lên 35.3%, tạo ra phần dư lớn đột biến ở đuôi phải (Fat Tail / Positive Skewness).
- **Khắc phục theo lý thuyết DA - SGU**:
  1. Kích thước tập Train là **$N = 567$ quan sát** (vượt xa ngưỡng mẫu lớn $N > 30$). Theo **Định lý Giới hạn Trung tâm (Central Limit Theorem - CLT)**, các ước lượng hệ số OLS vẫn tiệm cận phân phối chuẩn và không chệch.
  2. Khi thử nghiệm mô hình Log-Linear $\ln(Y)$, giá trị thống kê Shapiro-Wilk $W$ tăng vọt từ **0.637 lên 0.941**, khẳng định chuyển đổi Logarit giúp nắn phân phối về gần chuẩn hơn.

### 2.3. Khắc phục Hiện tượng Phương sai Thay đổi (Heteroscedasticity) bằng Sai số chuẩn bền vững HC3:
- Kiểm định Breusch-Pagan ($LM = 36.54, p = 2.65e-04$) bác bỏ giả thuyết phương sai không đổi do các ngân hàng quy mô khác nhau có biên độ biến động nợ xấu khác nhau.
- Khi áp dụng **Robust Standard Errors (HC3)**, sai số chuẩn được hiệu chỉnh độc lập với dạng phương sai sai số:
| Biến số                 |   Hệ số B |   SE Thông Thường |   p-value OLS |   SE Bền Vững (HC3) |   p-value HC3 (Đã Hiệu Chỉnh) |
|:------------------------|----------:|------------------:|--------------:|--------------------:|------------------------------:|
| const                   |  -0.0268  |           0.0265  |       0.31221 |             0.02766 |                       0.33292 |
| NPL                     |   1.06886 |           0.01492 |       0       |             0.04587 |                       0       |
| ROA                     |   0.07122 |           0.0486  |       0.14335 |             0.04801 |                       0.13856 |
| CAR                     |  -0.02374 |           0.01209 |       0.05012 |             0.01284 |                       0.06504 |
| LDR                     |  -0.00632 |           0.00288 |       0.0286  |             0.00414 |                       0.12726 |
| CIR                     |   0.00271 |           0.00328 |       0.4086  |             0.00566 |                       0.6319  |
| SIZE                    |  -4e-05   |           0.00037 |       0.91266 |             0.00033 |                       0.90309 |
| Credit_Growth           |   0.01136 |           0.00756 |       0.13322 |             0.00796 |                       0.15386 |
| GDP                     |   0.00249 |           0.00868 |       0.774   |             0.00659 |                       0.70527 |
| CPI                     |   0.00029 |           0.00025 |       0.24728 |             0.00024 |                       0.22822 |
| TUI                     |   2e-05   |           2e-05   |       0.26359 |             3e-05   |                       0.42138 |
| Macro_Regime_COVID      |  -0.00018 |           0.00081 |       0.82324 |             0.00079 |                       0.81861 |
| Macro_Regime_Post_COVID |   0.00183 |           0.00088 |       0.03804 |             0.00121 |                       0.13162 |

> [!IMPORTANT]
> **Kết luận trung thực sau hiệu chỉnh HC3 (Khắc phục P0):** Trên mô hình OLS 27 ngân hàng (bao gồm ngoại lệ tái cơ cấu `NVB`), sau khi áp dụng Sai số chuẩn mạnh HC3, **duy nhất biến quán tính `NPL` vẫn giữ ý nghĩa thống kê ở mức 5% ($p < 0.0001$)**, trong khi toàn bộ 11 biến nội tại và vĩ mô còn lại đều mất ý nghĩa ở ngưỡng $\alpha = 0.05$ (`CAR` chỉ còn $p = 0.065$, `LDR` $p = 0.127$, `Post_COVID` $p = 0.132$). Nguyên nhân cốt lõi là cú sốc cực đoan của riêng `NVB` (NPL đỉnh 35.3%) đã làm phình sai số chuẩn và **che khuất tín hiệu vĩ mô** của 26 ngân hàng bình thường. Khi thực hiện phân tích đối chứng **OLS Loại trừ `NVB` (26 NH lành mạnh + HC3)** tại Bước 08 (`reports/step_08_evaluation_report.md`), 3 tín hiệu cảnh báo sớm lập tức có ý nghĩa thống kê rất chặt: **`TUI` ($p_{\text{HC3}} = 0.00036$)**, **`CPI` ($p_{\text{HC3}} = 0.00745$)** và **`Credit_Growth` theo quý ($p_{\text{HC3}} = 0.01398$)**.

## 3. Kết Quả Tự Kiểm Thử (Self-Test Log)

| STT | Lệnh Kiểm Thử Tự Động (Assert) | Kỳ Vọng | Kết Quả Thực Tế |
| :---: | :--- | :--- | :---: |
| 1 | `abs(mean(resid)) < 1e-8` | Trung bình phần dư = 0 | **PASS (1.93e-15)** |
| 2 | `all(VIF <= 10.0)` | Triệt tiêu đa cộng tuyến | **PASS (Max VIF: 3.26)** |
| 3 | `Path(fig_07).exists()` | Biểu đồ Linearity 300 DPI | **PASS** |
| 4 | `Path(fig_08).exists()` | Biểu đồ Normality 300 DPI | **PASS** |
| 5 | `Path(fig_09).exists()` | Biểu đồ VIF trước/sau 300 DPI | **PASS** |
| 6 | `Path(fig_10).exists()` | Biểu đồ Homoscedasticity 300 DPI | **PASS** |

## 4. Điểm Dừng Xin Ý Kiến Bạn Trước Khi Sang Bước 06 (Mandatory Checkpoint)

Tại Bước 06 tiếp theo (Mô hình Tự Hồi Quy Chuỗi Thời Gian - Time-Series Autoregression AR(1), Naive Baseline & ARIMA):
Do rủi ro nợ xấu ngân hàng có tính chất tự hồi quy rất mạnh qua các quý liên tiếp:
1. **Về cấu trúc mô hình chuỗi thời gian**: Bạn đồng ý triển khai mô hình Tự hồi quy bậc 1 AR(1) ($y_{i, t+1} = \alpha + \rho \cdot y_{i, t} + \epsilon_{i, t}$) cho từng ngân hàng độc lập và mô hình Panel AR(1) trên toàn bộ 27 ngân hàng chứ?
2. **Về mô hình ARIMA/SARIMA**: Bạn có muốn kiểm tra tính dừng (Stationarity) bằng kiểm định nghiệm đơn vị Augmented Dickey-Fuller (ADF Test) trước khi chạy ARIMA không?