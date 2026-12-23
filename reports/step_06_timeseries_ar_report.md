# BÁO CÁO NGHIÊN CỨU BƯỚC 06: MÔ HÌNH CHUỖI THỜI GIAN TỰ HỒI QUY (AR1, NAIVE BASELINE & ARIMA)

**Đề tài**: Đánh giá hiệu quả tài chính và Dự báo rủi ro nợ xấu của các NHTM Việt Nam
**Quy chuẩn thực hiện**: DA - SGU Econometrics & Time-Series Pipeline

---

## 1. MỤC TIÊU VÀ BỐ CỤC PHÂN TÍCH CHUỖI THỜI GIAN

Trong các mô hình kinh tế lượng tài chính, tỷ lệ nợ xấu ($NPL$) của hệ thống ngân hàng thường có tính **quán tính rủi ro rất cao** (high persistence / credit risk inertia). Nợ xấu phát sinh từ các khoản nợ quá hạn (Nhóm 3 đến Nhóm 5) không thể giải quyết tức thời trong một quý mà cần lộ trình tái cơ cấu, trích lập dự phòng hoặc xử lý tài sản bảo đảm kéo dài nhiều quý liên tiếp.

Bước 06 triển khai nghiên cứu chuỗi thời gian chuyên sâu nhằm giải quyết 4 câu hỏi cốt lõi:
1. **Tính dừng của chuỗi nợ xấu**: Chuỗi nợ xấu của toàn ngành và từng ngân hàng dừng ở bậc gốc $I(0)$ hay bậc sai phân $I(1)$?
2. **Quán tính rủi ro toàn hệ thống**: Hệ số tự hồi quy bậc 1 ($\rho$) của toàn hệ thống là bao nhiêu? Việc loại trừ trường hợp ngoại lệ tái cơ cấu ($NVB$) làm thay đổi bức tranh rủi ro như thế nào?
3. **Sự phân hóa hành vi xử lý nợ giữa 3 nhóm ngân hàng**: Tại sao nhóm Big 4 có $\rho$ rất thấp trong khi nhóm Bán lẻ tư nhân và Tái cơ cấu lại có $\rho$ tiệm cận hoặc vượt qua 1.0?
4. **Độ chính xác dự báo thực nghiệm**: Liệu mô hình chuỗi thời gian AR(1) và ARIMA có vượt qua được mốc chuẩn ngây thơ Naive Baseline ($NPL_{t+1} = NPL_t$) trên tập dữ liệu kiểm thử độc lập (Test Set: 2024Q2 - 2024Q4)?

## 2. KIỂM ĐỊNH TÍNH DỪNG KÉP (DUAL STATIONARITY TESTS: ADF & KPSS)

### 2.1. Ma trận giả thuyết Thống kê
Để tránh hiện tượng hồi quy giả mạo (spurious regression) và xác định đúng bậc tích hợp $I(d)$, nghiên cứu phối hợp đồng thời 2 kiểm định bổ sung cho nhau:

- **Kiểm định Augmented Dickey-Fuller (ADF)**:
  + $H_0$: Chuỗi có nghiệm đơn vị (Non-stationary / Unit Root).
  + $H_1$: Chuỗi dừng (Stationary). Bác bỏ $H_0$ khi $p\text{-value} < 0.05$.
- **Kiểm định Kwiatkowski-Phillips-Schmidt-Shin (KPSS)**:
  + $H_0$: Chuỗi dừng quanh một hằng số (Level Stationary).
  + $H_1$: Chuỗi không dừng (Non-stationary). Bác bỏ $H_0$ khi $p\text{-value} < 0.05$.

### 2.2. Bảng kết quả Thực nghiệm trên Bậc Gốc I(0) và Sai phân Bậc 1 I(1)

| Chuỗi dữ liệu | ADF Stat (I0) | ADF p-val (I0) | KPSS Stat (I0) | KPSS p-val (I0) | Kết luận I(0) | ADF p-val (I1) | KPSS p-val (I1) | Kết luận I(1) |
|:---|:---:|:---:|:---:|:---:|:---|:---:|:---:|:---|
| **Toàn ngành (Trung bình)** | -3.0500 | 0.0305 | 0.5419 | 0.0322 | Dừng quanh xu thế / Gãy cấu trúc | 0.2974 | 0.1000 | Cần sai phân bậc cao hơn |
| **Toàn ngành (Trung vị)** | -2.1100 | 0.2405 | 0.2950 | 0.1000 | Chưa đủ cơ sở bác bỏ (Inconclusive) | 0.0000 | 0.1000 | Dừng sai phân bậc 1 - I(1) |
| **VCB (Big 4)** | -2.0961 | 0.2461 | 0.2020 | 0.1000 | Chưa đủ cơ sở bác bỏ (Inconclusive) | 0.0000 | 0.1000 | Dừng sai phân bậc 1 - I(1) |
| **VPB (Bán lẻ tư nhân)** | -2.6403 | 0.0850 | 0.4600 | 0.0513 | Chưa đủ cơ sở bác bỏ (Inconclusive) | 0.2574 | 0.1000 | Cần sai phân bậc cao hơn |
| **NVB (Tái cơ cấu)** | -4.4777 | 0.0002 | 0.6282 | 0.0201 | Dừng quanh xu thế / Gãy cấu trúc | 0.0176 | 0.1000 | Dừng sai phân bậc 1 - I(1) |

> **Nhận định Học thuật về Tính dừng**:
> - Đối với các ngân hàng lớn và chuỗi trung vị ngành (`VCB`, `Industry Median`), chuỗi $NPL$ ở bậc gốc $I(0)$ có $p\text{-value ADF} > 0.05$, không đủ điều kiện dừng. Sau khi lấy sai phân bậc 1 ($I(1)$), $p\text{-value ADF} < 0.0001$ và $p\text{-value KPSS} \ge 0.10$, khẳng định chuỗi **dừng sai phân bậc 1** $I(1)$ rõ nét.
> - Đối với chuỗi Trung bình Ngành (`Industry Mean`), cả ADF và KPSS đều bác bỏ ở mức 5% tại $I(0)$, phản ánh hiện tượng **gãy cấu trúc (structural break)** trong giai đoạn COVID-19 và suy thoái thị trường bất động sản 2022-2023.

## 3. PHÂN TÍCH HÀM TỰ TƯƠNG QUAN (ACF) VÀ TỰ TƯƠNG QUAN RIÊNG (PACF)

Biểu đồ ACF và PACF (Hình 11) được tính toán trên 8 độ trễ (tương đương 2 năm hoạt động) với dải tin cậy Bartlett $\pm 1.96 / \sqrt{T}$:

![Biểu đồ ACF và PACF](figures/fig_11_acf_pacf_plots.png)

- **Hàm Tự tương quan (ACF)**: Thể hiện quy luật suy giảm tiệm tiến hình học (geometric decay / tail-off) rất chậm từ quý 1 ($r_1 > 0.90$) đến quý 4 ($r_4 > 0.50$). Đây là dấu hiệu nhận diện kinh điển của một chuỗi mang tính tự hồi quy (Autoregressive process).
- **Hàm Tự tương quan riêng (PACF)**: Xuất hiện đỉnh nhọn vượt ngưỡng tin cậy 95% duy nhất tại độ trễ $k = 1$ (Spike at lag 1, $p_1 > 0.90$), sau đó lập tức triệt tiêu và rơi vào vùng ngẫu nhiên ở các độ trễ $k \ge 2$ (Cut-off after lag 1).
- **Kết luận Nhận dạng Mô hình (Box-Jenkins Identification)**: Quy luật ACF đuôi dài (tail-off) kết hợp PACF cắt cụt tại độ trễ 1 (cut-off at lag 1) là minh chứng toán học chuẩn xác khẳng định cấu trúc **AR(1)** là cấu trúc tự hồi quy tối ưu và đủ sức chứa phần lớn thông tin động học của nợ xấu ngân hàng.

## 4. MÔ HÌNH TỰ HỒI QUY DỮ LIỆU BẢNG PANEL AR(1)

Mô hình được ước lượng trên tập huấn luyện Train Set (2018Q2 - 2023Q2, 567 quan sát):

$$NPL_{i, t+1} = \beta_0 + \rho \cdot NPL_{i, t} + \epsilon_{i, t}$$

| Cấu hình Mô hình | Hệ số Quán tính ($\rho$) | Hệ số chặn ($\beta_0$) | $R^2$ Huấn luyện | $p\text{-value}$ ($\rho$) | Ý nghĩa Thống kê & Nghiệp vụ |
|:---|:---:|:---:|:---:|:---:|:---|
| **Toàn bộ 27 Ngân hàng** | **1.0800** | -0.0010 | 0.9121 | $1.49e-300$ | $\rho > 1.0$: Bị bóp méo bởi cú sốc nợ xấu cục bộ của ngân hàng tái cơ cấu NVB |
| **Loại trừ NVB (26 Ngân hàng)** | **0.8793** | 0.0026 | 0.7793 | $1.34e-180$ | $\rho = 0.88 < 1.0$: Chuỗi dừng, quán tính rủi ro thực tế của hệ thống ngân hàng lành mạnh |

> **Ý nghĩa Nghiệp vụ Ngân hàng Sâu sắc**:
> Khi có mặt $NVB$, nợ xấu nhảy vọt từ mức bình thường lên hơn $30\%$ trong giai đoạn 2022-2023 khiến độ dốc hồi quy bị kéo dốc lên $\rho = 1.08 > 1$, tạo ra trạng thái tự hồi quy bùng nổ (explosive regime). Khi loại trừ $NVB$, hệ số $\rho = 0.8793$ phản ánh trung thực rằng: **Nếu nợ xấu quý này của một ngân hàng lành mạnh là $2.0\%$, thì quán tính nội tại sẽ chuyển tiếp khoảng $1.76\%$ sang quý kế tiếp**, và chỉ có khoảng $0.24\%$ được giải tỏa hoặc xử lý trong quý.

## 5. PHÂN HÓA HỆ SỐ QUÁN TÍNH NỢ XẤU ($\rho$) TRÊN 27 NHTM

Ước lượng mô hình AR(1) riêng biệt cho từng ngân hàng trong 27 NHTM chỉ ra sự phân hóa cực kỳ sâu sắc giữa các khối ngân hàng:

### 5.1. Thống kê Hệ số Quán tính theo Phân nhóm Nghiệp vụ

| Nhóm Ngân hàng | Số lượng NH | $\rho$ Trung bình | $\rho$ Trung vị | $\rho$ Min | $\rho$ Max | Đặc trưng Quản trị Rủi ro |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **Big 4 (NHTM Nhà nước)** | 3 | **0.3591** | 0.2331 | 0.0898 | 0.7545 | Phân hóa theo chính sách dự phòng & phân khúc tín dụng |
| **NHTM Quy mô nhỏ / Tái cơ cấu** | 10 | **0.6827** | 0.6537 | 0.3430 | 1.1212 | Phân hóa theo chính sách dự phòng & phân khúc tín dụng |
| **NHTM Tư nhân / Bán lẻ** | 14 | **0.7847** | 0.8092 | 0.4146 | 1.1601 | Phân hóa theo chính sách dự phòng & phân khúc tín dụng |

### 5.2. Bảng Xếp hạng Chi tiết Hệ số Quán tính $\rho$ của 27 Ngân hàng

| STT | Mã NH | Nhóm Phân loại | $\rho$ (Hệ số trễ) | $\beta_0$ (Hằng số) | $R^2$ | $p\text{-value}$ | Đánh giá Mức độ Quán tính Rủi ro |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---|
| 1 | **LPB** | NHTM Tư nhân / Bán lẻ | 1.1601 | -0.0015 | 0.6204 | 2.2518e-05 | Bùng nổ (Explosive) |
| 2 | **NVB** | NHTM Quy mô nhỏ / Tái cơ cấu | 1.1212 | 0.0042 | 0.9542 | 3.4962e-14 | Bùng nổ (Explosive) |
| 3 | **TPB** | NHTM Tư nhân / Bán lẻ | 0.9946 | 0.0009 | 0.4807 | 4.9215e-04 | Quán tính rất cao |
| 4 | **VIB** | NHTM Tư nhân / Bán lẻ | 0.9865 | 0.0010 | 0.7162 | 1.3351e-06 | Quán tính rất cao |
| 5 | **VBB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.9686 | 0.0019 | 0.8789 | 3.7378e-10 | Quán tính rất cao |
| 6 | **VPB** | NHTM Tư nhân / Bán lẻ | 0.9401 | 0.0033 | 0.8052 | 3.5451e-08 | Quán tính rất cao |
| 7 | **TCB** | NHTM Tư nhân / Bán lẻ | 0.8837 | 0.0009 | 0.8837 | 2.5419e-10 | Quán tính rất cao |
| 8 | **MSB** | NHTM Tư nhân / Bán lẻ | 0.8327 | 0.0039 | 0.6364 | 1.4778e-05 | Quán tính rất cao |
| 9 | **OCB** | NHTM Tư nhân / Bán lẻ | 0.8253 | 0.0046 | 0.5004 | 3.3496e-04 | Quán tính rất cao |
| 10 | **HDB** | NHTM Tư nhân / Bán lẻ | 0.7931 | 0.0036 | 0.4059 | 1.8964e-03 | Quán tính trung bình |
| 11 | **VAB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.7850 | 0.0044 | 0.5997 | 3.7790e-05 | Quán tính trung bình |
| 12 | **BID** | Big 4 (NHTM Nhà nước) | 0.7545 | 0.0040 | 0.5719 | 7.3041e-05 | Quán tính trung bình |
| 13 | **BVB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.7303 | 0.0079 | 0.4932 | 3.8669e-04 | Quán tính trung bình |
| 14 | **EIB** | NHTM Tư nhân / Bán lẻ | 0.7153 | 0.0061 | 0.4477 | 9.1085e-04 | Quán tính trung bình |
| 15 | **KLB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.6833 | 0.0082 | 0.4805 | 4.9413e-04 | Quán tính trung bình |
| 16 | **SSB** | NHTM Tư nhân / Bán lẻ | 0.6650 | 0.0060 | 0.5241 | 2.0734e-04 | Quán tính trung bình |
| 17 | **STB** | NHTM Tư nhân / Bán lẻ | 0.6626 | 0.0055 | 0.7262 | 9.4433e-07 | Quán tính trung bình |
| 18 | **ABB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.6241 | 0.0104 | 0.3656 | 3.6881e-03 | Quán tính trung bình |
| 19 | **SHB** | NHTM Tư nhân / Bán lẻ | 0.5628 | 0.0107 | 0.2736 | 1.4973e-02 | Quán tính trung bình |
| 20 | **ACB** | NHTM Tư nhân / Bán lẻ | 0.5491 | 0.0037 | 0.2075 | 3.7991e-02 | Quán tính trung bình |
| 21 | **PGB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.5409 | 0.0132 | 0.3444 | 5.1608e-03 | Quán tính trung bình |
| 22 | **NAB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.5211 | 0.0092 | 0.2620 | 1.7692e-02 | Quán tính trung bình |
| 23 | **SGB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.5090 | 0.0102 | 0.4801 | 4.9828e-04 | Quán tính trung bình |
| 24 | **MBB** | NHTM Tư nhân / Bán lẻ | 0.4146 | 0.0077 | 0.1343 | 1.0227e-01 | Hấp thụ & Xử lý nợ nhanh |
| 25 | **BAB** | NHTM Quy mô nhỏ / Tái cơ cấu | 0.3430 | 0.0047 | 0.1146 | 1.3342e-01 | Hấp thụ & Xử lý nợ nhanh |
| 26 | **CTG** | Big 4 (NHTM Nhà nước) | 0.2331 | 0.0109 | 0.0548 | 3.0714e-01 | Hấp thụ & Xử lý nợ nhanh |
| 27 | **VCB** | Big 4 (NHTM Nhà nước) | 0.0898 | 0.0080 | 0.0081 | 6.9860e-01 | Hấp thụ & Xử lý nợ nhanh |

### 5.3. Luận giải Thống kê & Giả thuyết Nghiệp vụ Ngân hàng về Sự Phân hóa $\rho$

1. **Khối NHTM Nhà nước niêm yết (3/4 Big 4: VCB, BID, CTG — không bao gồm Agribank) - $\rho$ trung bình $0.3591$**:
   - `VCB` có $\rho = 0.0898$ ($p = 0.699$) và `CTG` có $\rho = 0.2331$ ($p = 0.307$), đều không có ý nghĩa thống kê ở mức 5% trên mẫu nhỏ $T = 21$ quý huấn luyện, trong khi `BID` có $\rho = 0.7545$ ($p < 0.001$).
   - **Bản chất thống kê & giả thuyết nghiệp vụ**: Về thống kê, nợ xấu của `VCB` (`0.6%–1.4%`, độ lệch chuẩn `0.22%`) và `CTG` (`0.9%–1.9%`, độ lệch chuẩn `0.26%`) dao động rất hẹp quanh mức sàn ổn định mà không hình thành xu thế tăng kéo dài (cộng thêm sai lệch lệch xuống *Hurwicz bias* trên chuỗi ngắn $T = 21$). Về giả thuyết nghiệp vụ (đối chiếu bối cảnh ngành, lưu ý file `Data.xlsx` không chứa cột `LLR`), các ngân hàng quốc doanh đầu ngành thường duy trì tỷ lệ bao phủ nợ xấu cao, giúp chủ động trích lập và xử lý nợ nội bảng nhanh, giữ biên độ NPL ổn định.

2. **Khối NHTM Bán lẻ & Tiêu dùng Năng động (VPB, VIB, TCB...) - $\rho$ trung bình $0.7847$**:
   - `VIB` có $\rho = 0.9865$, `VPB` có $\rho = 0.9401$, `LPB` có $\rho = 1.1601$.
   - **Bản chất thống kê & giả thuyết nghiệp vụ**: Một phần do NPL của nhóm này có xu hướng dịch chuyển tăng rõ rệt qua giai đoạn 2021–2023; đồng thời gắn với đặc thù phân khúc bán lẻ (vay mua nhà, ô tô, thẻ tín dụng, tài chính tiêu dùng) có quy mô khoản vay phân tán, lộ trình thu hồi và xử lý tài sản bảo đảm kéo dài nhiều quý.

3. **Khối NHTM Quy mô nhỏ & Diện Tái cơ cấu (NVB, SGB, PGB...) - $\rho$ trung bình $0.6827$**:
   - `NVB` có $\rho = 1.1212 > 1.0$, phản ánh trạng thái bùng nổ nợ xấu khi các khoản nợ tiềm ẩn được bóc tách và ghi nhận dồn dập trong quá trình tái cơ cấu.

## 6. ĐÁNH GIÁ ĐỘ CHÍNH XÁC DỰ BÁO TRÊN TẬP TEST ĐỘC LẬP (2024Q2 - 2024Q4)

Tập kiểm thử độc lập bao gồm **81 quan sát thực tế** (27 ngân hàng $\times$ 3 quý năm 2024). Để tránh 3 quan sát cực trị tái cơ cấu của `NVB` làm lệch đánh giá trên các ngân hàng bình thường, bảng dưới trình bày song song kết quả trên **81 quan sát** và **78 quan sát (26 NH lành mạnh, loại `NVB`)**, xếp hạng theo $R^2$ giảm dần:

| Hạng (81 obs) | Mô hình Dự báo Chuỗi thời gian | MAE (81 obs) | RMSE (81 obs) | MAPE (81 obs) | $R^2$ (81 obs) | MAE (78 obs, No NVB) | $R^2$ (78 obs, No NVB) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **#1** | **Panel AR(1) Loại trừ NVB** | **0.4303%** | **1.0117%** | 14.54% | **0.9341** | 0.2960% | 0.8402 |
| **#2** | **Naive Baseline (y_{t+1} = y_t)** | **0.5407%** | **1.5222%** | 14.43% | **0.8508** | 0.2885% | 0.8398 |
| **#3** | **Panel AR(1) Toàn bộ (27 NH)** | **0.6350%** | **1.9193%** | 15.60% | **0.7628** | 0.3027% | 0.8131 |
| **#4** | **Moving Average MA(2)** | **0.5778%** | **1.9731%** | 14.39% | **0.7493** | 0.2660% | 0.8687 |
| **#5** | **Moving Average MA(4)** | **0.5824%** | **2.1075%** | 14.64% | **0.7140** | 0.2615% | 0.8673 |
| **#6** | **27 Mô hình AR(1) Cá thể** | **0.7237%** | **2.2290%** | 17.36% | **0.6801** | 0.3297% | 0.8189 |

> **Kết luận Trung thực về Năng lực Dự báo Chuỗi thời gian**:
> 1. **Trên toàn bộ 81 quan sát Test (gồm `NVB`)**: `Panel AR(1) Loại trừ NVB` xếp **#1** với **MAE = 0.4303%**, **RMSE = 1.0117%**, và **$R^2 = 0.9341$** (so với Naive: MAE = `0.5407%`, $R^2 = 0.8508$). Lợi thế chủ yếu đến từ việc $\rho = 0.8793 < 1$ bám sát nhịp hạ nhiệt nợ xấu của `NVB` tốt hơn dự báo phẳng (Naive) hay bùng nổ (Panel Full $\rho = 1.08$).
> 2. **Trên 26 ngân hàng lành mạnh (78 quan sát, loại `NVB`)**: `Panel AR(1) Loại trừ NVB` (**MAE = 0.2960%**, $R^2 = 0.8402$) và `Naive Baseline` (**MAE = 0.2885%**, $R^2 = 0.8398$) cho độ chính xác rất sát nhau — khẳng định trong khung thời gian ngắn 1 quý, quán tính nợ xấu cực mạnh khiến Naive là mốc chuẩn rất khó vượt xa.
> 3. **Giải thích Đánh đổi Gom mẫu (Pooling Trade-off)**: 27 mô hình AR(1) cá thể chỉ có 21 quý huấn luyện/ngân hàng nên chịu phương sai ước lượng lớn, kém xa mô hình Panel gom mẫu 546 quan sát.

## 7. MÔ HÌNH TỐI ƯU ARIMA VÀ DỰ PHÓNG NỢ XẤU 4 QUÝ NĂM 2025

Dựa trên tìm kiếm lưới (Grid Search) tối thiểu hóa tiêu chuẩn AIC:

- **Ngành (Trung bình)**: Mô hình tối ưu $\text{ARIMA}(1, 0, 0)$, $\text{AIC} = -247.15$.
- **VCB (Big 4)**: Mô hình tối ưu $\text{ARIMA}(2, 0, 1)$, $\text{AIC} = -271.83$.
- **VPB (Bán lẻ)**: Mô hình tối ưu $\text{ARIMA}(1, 0, 0)$, $\text{AIC} = -216.60$.
- **NVB (Tái cơ cấu)**: Mô hình tối ưu $\text{ARIMA}(2, 0, 1)$, $\text{AIC} = -107.21$.

### Bảng Dự phóng Tỷ lệ Nợ xấu 4 Quý năm 2025 (Kèm Khoảng tin cậy 95%)

| Chuỗi Phân tích | Mô hình | 2025Q1 (KTC 95%) | 2025Q2 (KTC 95%) | 2025Q3 (KTC 95%) | 2025Q4 (KTC 95%) |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Ngành (Trung bình)** | ARIMA(1, 0, 0) | **2.84%** [2.34%, 3.33%] | **2.80%** [2.13%, 3.48%] | **2.77%** [1.97%, 3.58%] | **2.75%** [1.85%, 3.64%] |
| **VCB (Big 4)** | ARIMA(2, 0, 1) | **1.08%** [0.78%, 1.39%] | **0.98%** [0.65%, 1.32%] | **1.06%** [0.68%, 1.44%] | **0.97%** [0.58%, 1.36%] |
| **VPB (Bán lẻ)** | ARIMA(1, 0, 0) | **4.21%** [3.34%, 5.08%] | **4.22%** [3.06%, 5.38%] | **4.23%** [2.89%, 5.57%] | **4.24%** [2.77%, 5.70%] |
| **NVB (Tái cơ cấu)** | ARIMA(2, 0, 1) | **13.63%** [8.18%, 19.08%] | **7.80%** [0.00%, 16.30%] | **2.35%** [0.00%, 13.46%] | **0.00%*** [0.00%, 10.88%] |

> *Ghi chú ràng buộc không âm (`*`):* Do tỷ lệ nợ xấu về bản chất toán học và kinh tế thỏa $\text{NPL} \ge 0\%$, mọi giá trị dự phóng điểm và cận dưới KTC 95% đều được chặn dưới tại `0.00%`. Riêng `NVB` tại `2025Q4`, ngoại suy tuyến tính thô từ `ARIMA(2, 0, 1)` giảm về `-2.41%` do đà giảm rất dốc trong giai đoạn xử lý nợ VAMC cuối 2024, nên được chặn về `0.00%` và cần diễn giải thận trọng như giới hạn của mô hình ARIMA đơn biến tuyến tính trước các cú sốc tái cơ cấu đột biến.

![Dự báo Chuỗi Thời gian và Phân hóa Quán tính](figures/fig_12_ar_arima_forecast.png)

## 8. BÀN GIAO DỮ LIỆU VÀ CẦU NỐI SANG BƯỚC 07 (GOM CỤM K-MEANS & HIERARCHICAL)

Hệ số quán tính rủi ro $\rho$ được ước lượng tại Bước 06 cung cấp một **biến đặc trưng động học (Dynamic Risk Feature)** cực kỳ quý giá. Khi bước sang Bước 07 (Gom cụm phân tích hiệu quả tài chính và rủi ro):
1. Chúng ta có thể kết hợp các chỉ số tĩnh ($ROA, CAR, CIR, LDR, NPL$) với chỉ số động $\rho$ để phân cụm chính xác các nhóm ngân hàng 'An toàn cao - Nợ xấu triệt tiêu nhanh' đối lập với 'Rủi ro cao - Nợ xấu bám dai dẳng'.
2. Các thuật toán Gom cụm như K-Means, Phân cấp (Hierarchical Ward Clustering) và giảm chiều PCA sẽ làm sáng tỏ bản chất phân nhóm tự nhiên của hệ thống ngân hàng Việt Nam.
