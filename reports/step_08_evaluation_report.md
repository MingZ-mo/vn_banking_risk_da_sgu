# BÁO CÁO BƯỚC 08: ĐÁNH GIÁ TỔNG HỢP MÔ HÌNH, OLS NO-NVB & STRESS TESTING THUẦN VĨ MÔ

*Dự án: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu của các NHTM Việt Nam*
*Nguyên tắc: ZERO HALLUCINATION — Trích xuất trực tiếp từ `src/step_08_evaluation_final.py`*

---

## 1. BẢNG SO SÁNH HIỆU NĂNG DỰ BÁO TRÊN TẬP TEST ĐỘC LẬP (2024Q2 – 2024Q4)

### 1.1. Trên toàn bộ 81 quan sát Test (bao gồm 3 quý ngoại lệ tái cơ cấu `NVB`)
| Hạng | Mô hình | $R^2$ Test | MAE (%) | RMSE (%) | MAPE (%) |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **4. Hồi quy Đa biến OLS (26 NH - loại NVB)** | **0.9411** | 0.4365% | 0.9564% | 16.01% |
| #2 | **9. Panel AR(1) Loại trừ NVB (26 NH)** | **0.9341** | 0.4303% | 1.0117% | 14.54% |
| #3 | **7. Random Forest Regressor** | **0.8826** | 0.4998% | 1.3504% | 15.50% |
| #4 | **2. Naive Baseline (y_{t+1} = y_t)** | **0.8508** | 0.5407% | 1.5222% | 14.43% |
| #5 | **6. Hồi quy Lasso (L1 Penalty)** | **0.7648** | 0.6711% | 1.9114% | 18.40% |
| #6 | **8. Panel AR(1) Toàn bộ (27 NH)** | **0.7628** | 0.6350% | 1.9193% | 15.60% |
| #7 | **5. Hồi quy Ridge (L2 Penalty)** | **0.7603** | 0.6743% | 1.9295% | 18.42% |
| #8 | **3. Hồi quy Đa biến OLS (27 NH - có NVB)** | **0.7579** | 0.6764% | 1.9392% | 18.42% |
| #9 | **1. Mean Baseline** | **-0.0572** | 1.4881% | 4.0522% | 39.67% |

### 1.2. Trên 78 quan sát của 26 Ngân hàng lành mạnh (loại trừ `NVB`)
| Hạng | Mô hình | $R^2$ Test | MAE (%) | RMSE (%) | MAPE (%) |
|:---:|:---|:---:|:---:|:---:|:---:|
| #1 | **7. Random Forest Regressor** | **0.8414** | 0.2966% | 0.3924% | 15.05% |
| #2 | **9. Panel AR(1) Loại trừ NVB (26 NH)** | **0.8402** | 0.2960% | 0.3939% | 14.26% |
| #3 | **2. Naive Baseline (y_{t+1} = y_t)** | **0.8398** | 0.2885% | 0.3944% | 13.56% |
| #4 | **4. Hồi quy Đa biến OLS (26 NH - loại NVB)** | **0.8249** | 0.3194% | 0.4123% | 15.86% |
| #5 | **8. Panel AR(1) Toàn bộ (27 NH)** | **0.8131** | 0.3027% | 0.4260% | 14.37% |
| #6 | **6. Hồi quy Lasso (L1 Penalty)** | **0.7701** | 0.3437% | 0.4723% | 17.29% |
| #7 | **5. Hồi quy Ridge (L2 Penalty)** | **0.7681** | 0.3442% | 0.4744% | 17.30% |
| #8 | **3. Hồi quy Đa biến OLS (27 NH - có NVB)** | **0.7677** | 0.3444% | 0.4748% | 17.29% |
| #9 | **1. Mean Baseline** | **-0.0593** | 0.8066% | 1.0140% | 37.78% |

> **Nhận định trung thực & sắc bén (Khắc phục P0):**
> 1. Khi tách riêng 26 ngân hàng lành mạnh (78 quan sát Test), **Naive Baseline (`MAE = 0.2885%`, $R^2 = 0.8398$)**, **Panel AR(1) No-NVB (`MAE = 0.2960%`, $R^2 = 0.8402$)** và **Random Forest (`MAE = 0.2966%`, $R^2 = 0.8414$)** đạt độ chính xác rất sát nhau — khẳng định trong khung thời gian 1 quý, quán tính nợ xấu cực mạnh khiến Naive là chuẩn cơ sở rất khó vượt xa.
> 2. Khi đánh giá trên đủ 81 quan sát (gồm `NVB`), cả **OLS Loại trừ NVB ($R^2 = 0.9411$, `MAE = 0.4365%`)** và **Panel AR(1) Loại trừ NVB ($R^2 = 0.9341$, `MAE = 0.4303%`)** đều vượt trội hoàn toàn so với các mô hình huấn luyện dính `NVB` (như OLS 27 NH chỉ đạt $R^2 = 0.7579$ do hệ số trễ bị kéo lên `1.0689 > 1`). *(Ghi chú: Ridge, Lasso và Random Forest tại Bước 08 được huấn luyện thống nhất trên bộ **12 biến sau loại `ROE`** nên `Random Forest` đạt $R^2 = 0.8826, \text{MAE} = 0.4998\%$, hơi khác với bảng 13 biến có `ROE` ở Bước 04 là $R^2 = 0.8804, \text{MAE} = 0.495\%$.)*

## 2. MÔ HÌNH OLS LOẠI TRỪ NVB (26 NH LÀNH MẠNH — 546 QUAN SÁT TRAIN) & SAI SỐ CHUẨN MẠNH HC3

- **$R^2$ Train:** `0.7940` | **Adj $R^2$ Train:** `0.7894` | **Hệ số chặn `const`:** `-0.04519` ($p_{\text{HC3}} = 0.01109$)

| Biến số | Hệ số $B$ | SE (HC3) | $t$-stat (HC3) | $p$-value (HC3) | Standardized $\beta^*$ | Ý nghĩa thống kê ($\alpha=0.05$) |
|:---|---:|---:|---:|---:|---:|:---|
| `NPL` | +0.86010 | 0.04632 | +18.569 | 0.00000 | +0.8635 | **Có ý nghĩa** |
| `TUI` | +0.00004 | 0.00001 | +3.571 | 0.00036 | +0.0779 | **Có ý nghĩa** |
| `CPI` | +0.00047 | 0.00018 | +2.676 | 0.00745 | +0.0517 | **Có ý nghĩa** |
| `SIZE` | -0.00044 | 0.00028 | -1.578 | 0.11455 | -0.0474 | Không có ý nghĩa |
| `Credit_Growth` | +0.01113 | 0.00453 | +2.458 | 0.01398 | +0.0405 | **Có ý nghĩa** |
| `LDR` | +0.00341 | 0.00319 | +1.068 | 0.28561 | +0.0342 | Không có ý nghĩa |
| `ROA` | +0.03254 | 0.04334 | +0.751 | 0.45278 | +0.0284 | Không có ý nghĩa |
| `CAR` | -0.00898 | 0.01048 | -0.857 | 0.39138 | -0.0273 | Không có ý nghĩa |
| `Macro_Regime_Post_COVID` | +0.00055 | 0.00063 | +0.871 | 0.38372 | +0.0243 | Không có ý nghĩa |
| `CIR` | +0.00125 | 0.00537 | +0.232 | 0.81622 | +0.0167 | Không có ý nghĩa |
| `Macro_Regime_COVID` | +0.00025 | 0.00059 | +0.415 | 0.67845 | +0.0117 | Không có ý nghĩa |
| `GDP` | -0.00139 | 0.00582 | -0.238 | 0.81157 | -0.0053 | Không có ý nghĩa |

> **Phát hiện kinh tế đắt giá (Khắc phục hiện tượng che khuất bởi ngoại lệ `NVB`):**
> Trong mô hình OLS 27 NH (có `NVB`), sau khi hiệu chỉnh HC3 ở Bước 05, toàn bộ 11 biến ngoài `NPL_t` đều mất ý nghĩa thống kê ở mức 5% do cú sốc cực đoan `NVB` (35.3%) làm phình sai số chuẩn. Khi loại trừ `NVB` khỏi tập huấn luyện, **3 tín hiệu cảnh báo sớm lập tức có ý nghĩa thống kê rất chặt ($p_{\text{HC3}} < 0.02$)** và đúng chiều kỳ vọng kinh tế:
> - **`TUI` (Bất định truyền thông kinh tế):** $B = +0.000044$, $p_{\text{HC3}} = 0.00036$ — truyền thông bất định tăng (+50 bài/quý) đi kèm nợ xấu quý sau tăng `+0.22%`.
> - **`CPI` (Lạm phát):** $B = +0.00047$, $p_{\text{HC3}} = 0.00745$ — lạm phát tăng `+2.0` điểm phần trăm đi kèm nợ xấu quý sau tăng `+0.094%`.
> - **`Credit_Growth` (Tăng trưởng tín dụng theo quý QoQ):** $B = +0.01113$, $p_{\text{HC3}} = 0.01398$ — mở rộng tín dụng nhanh theo quý đi kèm áp lực nợ xấu gia tăng.

### 2.1. Bổ sung: Hồi quy Cấu trúc Mức độ Nợ xấu (Level OLS bỏ `NPL_t`, 26 NH lành mạnh + HC3)
Nhằm trả lời câu hỏi *"Đặc điểm nội tại & vĩ mô nào gắn liền với mặt bằng nợ xấu cao/thấp giữa các ngân hàng?"* (không để quán tính `NPL_t` hấp thụ hết phương sai), mô hình Level OLS ($R^2_{\text{Train}} = 0.1820$) chỉ ra các yếu tố có liên kết rõ nhất:
| Biến số | Hệ số $B$ | $p$-value (HC3) | Chiều liên kết |
|:---|---:|---:|:---|
| `ROA` | -0.20856 | 0.05504 | Nghịch (-) |
| `CAR` | +0.04037 | 0.09788 | Thuận (+) |
| `LDR` | +0.02226 | 0.00015 | Thuận (+) |
| `SIZE` | -0.00252 | 0.00000 | Nghịch (-) |
| `CPI` | +0.00089 | 0.01499 | Thuận (+) |

## 3. KẾT QUẢ KIỂM ĐỊNH SỨC CHỊU ĐỰNG THUẦN VĨ MÔ (STRESS TESTING — OLS NO-NVB)

**Thiết kế kịch bản chuẩn đơn vị (KHÔNG nhân tay `NPL` đầu vào; `Credit_Growth` tính theo quý QoQ):**
- **Phục hồi (Favorable):** `GDP = 7.5%`, `CPI = 102.0`, `TUI = 15`, `Credit_Growth = 3.0%/quý`, `CAR +1.5%`, `ROA +0.3%`, `LDR -5%`, `CIR -3%`.
- **Cơ sở (Baseline):** `GDP = 6.5%`, `CPI = 103.5`, `TUI = 35`, `Credit_Growth = 3.5%/quý` (~14%/năm), chỉ số nội tại giữ nguyên mức trung bình từng cụm.
- **Căng thẳng (Adverse Stress):** `GDP = 3.5%`, `CPI = 105.5`, `TUI = 85` (ngang đỉnh 2022Q4), `Credit_Growth = 5.5%/quý`, `CAR -1.5%`, `ROA -0.5%`, `LDR +10%`, `CIR +6%`.

| Thực thể / Phân cụm | Kịch bản | NPL Gốc (%) | Dự báo 1Q `t+1` (KTC 95%) | Dự báo Tích lũy 4Q `t+4` (%) |
|:---|:---|:---:|:---:|:---:|
| **26 NH Lành mạnh (Toàn ngành)** | Phục hồi (Favorable) | 2.05% | **1.92%** [1.79%, 2.06%] | **1.65%** |
| **26 NH Lành mạnh (Toàn ngành)** | Cơ sở (Baseline) | 2.05% | **2.11%** [2.02%, 2.20%] | **2.26%** |
| **26 NH Lành mạnh (Toàn ngành)** | Căng thẳng (Adverse Stress) | 2.05% | **2.49%** [2.33%, 2.65%] | **3.48%** |
| **Cụm 0: Trụ cột Big 4 & SHB** | Phục hồi (Favorable) | 1.60% | **1.48%** [1.33%, 1.63%] | **1.21%** |
| **Cụm 0: Trụ cột Big 4 & SHB** | Cơ sở (Baseline) | 1.60% | **1.67%** [1.55%, 1.78%] | **1.82%** |
| **Cụm 0: Trụ cột Big 4 & SHB** | Căng thẳng (Adverse Stress) | 1.60% | **2.04%** [1.87%, 2.22%] | **3.04%** |
| **Cụm 2: Tư nhân Bán lẻ** | Phục hồi (Favorable) | 1.99% | **1.87%** [1.74%, 2.01%] | **1.62%** |
| **Cụm 2: Tư nhân Bán lẻ** | Cơ sở (Baseline) | 1.99% | **2.06%** [1.97%, 2.16%] | **2.23%** |
| **Cụm 2: Tư nhân Bán lẻ** | Căng thẳng (Adverse Stress) | 1.99% | **2.44%** [2.28%, 2.60%] | **3.45%** |
| **Cụm 1: NHTM Nhỏ/TB** | Phục hồi (Favorable) | 2.24% | **2.11%** [1.97%, 2.25%] | **1.83%** |
| **Cụm 1: NHTM Nhỏ/TB** | Cơ sở (Baseline) | 2.24% | **2.30%** [2.20%, 2.40%] | **2.44%** |
| **Cụm 1: NHTM Nhỏ/TB** | Căng thẳng (Adverse Stress) | 2.24% | **2.68%** [2.51%, 2.85%] | **3.66%** |

![Stress Testing Thuần Vĩ mô](figures/fig_15_scenario_forecast_intervals.png)
