# BÁO CÁO BƯỚC 00: KHỞI TẠO MÔI TRƯỜNG & KIỂM TOÁN SƠ BỘ DATA.XLSX

*Dự án: Đánh giá hiệu quả tài chính (Gom cụm) và Dự báo rủi ro nợ xấu (Hồi quy & Chuỗi thời gian) của các NHTM Việt Nam*
*Giáo trình DA - SGU & Pipeline 8 bước chuẩn nghiên cứu định lượng tài chính - ngân hàng*
*Ngày thực hiện: 2026-11-14 | Quy tắc: ZERO HALLUCINATION (Trích xuất 100% từ code thực thi)*

---

## 1. Khởi Tạo Cấu Trúc Thư Mục & Trạng Thái Môi Trường Python

### 1.1. Cấu trúc thư mục dự án:
Đã khởi tạo đầy đủ các thư mục theo kiến trúc chuẩn:
- `data/raw/`: Chứa file gốc `Data.xlsx` (được bảo toàn tuyệt đối, chỉ đọc - không ghi đè).
- `data/interim/`: Chứa dữ liệu sau khi ghép nối trung gian giữa các sheets.
- `data/processed/`: Chứa `clean_data.csv` và các tập dữ liệu đã làm sạch, xử lý Outlier.
- `src/`: Chứa các script Python thực thi theo từng bước (`step_01` -> `step_08`).
- `reports/`: Chứa các báo cáo Markdown định kỳ theo từng bước kiểm thử.
- `reports/figures/`: Chứa biểu đồ trực quan hóa độ phân giải cao (300 DPI).

### 1.2. Kiểm tra phiên bản thư viện Python (Requirements check):
| Thư viện / Công cụ | Phiên bản hiện tại | Yêu cầu tối thiểu | Trạng thái |
| :--- | :--- | :--- | :--- |
| `Python` | `3.11.9` | `>= 3.9` | **PASSED** |
| `pandas` | `2.2.2` | `>= 2.0.0` | **PASSED** |
| `numpy` | `2.4.6` | `>= 1.24.0` | **PASSED** |
| `statsmodels` | `0.15.0` | `>= 0.14.0` | **PASSED** |
| `scipy` | `1.17.1` | `>= 1.10.0` | **PASSED** |
| `sklearn` | `1.9.1` | `>= 1.3.0` | **PASSED** |
| `matplotlib` | `3.11.2` | `>= 3.7.0` | **PASSED** |
| `seaborn` | `0.13.2` | `>= 0.12.0` | **PASSED** |
| `openpyxl` | `3.1.5` | `>= 3.1.0` | **PASSED** |
| `streamlit` | `1.67.0` | `>= 1.30.0` | **PASSED** |

> [!NOTE]
> Toàn bộ các thư viện cốt lõi cho Data Science, Kinh tế lượng (Econometrics), Machine Learning và Dashboard đều đã sẵn sàng.

## 2. Kết Quả Quét File `data/raw/Data.xlsx` (13 Sheets Hiện Có)

File `Data.xlsx` bao gồm chính xác **13 sheets**. Bảng tổng hợp sơ bộ kích thước (`shape`) từng sheet:

| STT | Tên Sheet | Số dòng (Rows) | Số cột (Cols) | Ghi chú Header & Nội dung sơ bộ |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **`Data`** | 756 | 11 | Có header chuẩn |
| 2 | **`Sheet2`** | 81 | 9 | Header bị mất (dòng đầu tiên là dữ liệu BID 2025Q1) |
| 3 | **`TTS`** | 57 | 29 | Có header chuẩn |
| 4 | **`Du no`** | 56 | 29 | Có header chuẩn |
| 5 | **`HDV`** | 56 | 29 | Có header chuẩn |
| 6 | **`CASA`** | 56 | 29 | Có header chuẩn |
| 7 | **`NPL`** | 56 | 29 | Có header chuẩn |
| 8 | **`Sheet1`** | 837 | 5 | Có header chuẩn |
| 9 | **`ROA`** | 56 | 29 | Có header chuẩn |
| 10 | **`ROE`** | 56 | 29 | Có header chuẩn |
| 11 | **`VCSH`** | 56 | 29 | Có header chuẩn |
| 12 | **`FTU`** | 37 | 16 | Có header chuẩn |
| 13 | **`Macro`** | 3 | 57 | Có header chuẩn |

---
## 3. Phân Tích Cấu Trúc 3 Sheets Cốt Lõi: `Data`, `Sheet1`, `Sheet2`

### 3.1. Sheet `Data` (Bảng chính giai đoạn 2018Q1 – 2024Q4)
- **Kích thước thực tế**: `756` dòng $\times$ `11` cột.
- **Danh sách các cột**: `Bank, Time, LDR, TUI, SIZE, ROA, CAR, NPL, CIR, GDP, CPI`.
- **Số lượng ngân hàng**: `27` NHTM.
- **Khoảng thời gian**: `2018Q1 -> 2024Q4` (`28` quý: 28 quý liên tục).
- **Kiểm tra tính cân bằng**: $27 \text{ ngân hàng} \times 28 \text{ quý} = 756 \text{ dòng}$ (Bảng cân bằng hoàn hảo - Balanced Panel).
- **ĐẶC BIỆT CHÚ Ý VỀ NPL = 0.0**: Phát hiện chính xác **`19` bản ghi có `NPL == 0.0`** (ngụy trang giá trị thiếu bằng số 0, tập trung ở các quý đầu của NAB, BVB, VAB, NVB).
- **Giá trị thiếu NaN**: Không có ô NaN chính thức (bị điền số 0 ngụy trang).

### 3.2. Sheet `Sheet1` (Bảng dữ liệu bổ sung ROE, Quy mô và Dư nợ/Huy động)
- **Kích thước thực tế**: `837` dòng $\times$ `5` cột.
- **Danh sách các cột**: `ROE, Size, Equity, Du no, HDV`.
- **Nhận xét quan trọng về cấu trúc**: Sheet này **KHÔNG CÓ cột `Bank` và `Time`** (`has_bank_column = False`, `has_time_column = False`).
- **Số dòng (837 dòng)**: Tương ứng chính xác với 31 quý của 27 ngân hàng ($27 \times 31 = 837$ dòng, bao gồm 28 quý 2018-2024 và 3 quý 2025).
- Để ghép chính xác sang bảng chính, cần dùng công thức kiểm chứng toán học: $\ln(\text{Size}) = \text{SIZE}$, $\frac{\text{Equity}}{\text{Size}} = \text{CAR}$, $\frac{\text{Du no}}{\text{HDV}} = \text{LDR}$ nhằm khóa đúng thứ tự ngân hàng.

### 3.3. Sheet `Sheet2` (Dữ liệu mở rộng 3 quý năm 2025: 2025Q1 – 2025Q3)
- **Kích thước khi đọc `header=None`**: `81` dòng $\times$ `9` cột.
- **Hiện trạng mất header**: Dòng đầu tiên trong Excel bị đặt làm tiêu đề cột nếu đọc mặc định, thực tế là bản ghi của BID quý 2025Q1: `['BID', '2025Q1', np.float64(0.963), np.float64(5.370638028), np.float64(14.86497147), np.float64(0.008), np.float64(0.055), np.float64(0.019), np.float64(0.33)]`.
- **Số lượng dòng (81 dòng)**: Tương ứng $27 \text{ ngân hàng} \times 3 \text{ quý} = 81$ dòng (`2025Q1`, `2025Q2`, `2025Q3`).
- **Cột vĩ mô bị thiếu**: Sheet2 thiếu cột `GDP` và `CPI`, đồng thời biến `TUI` bị thay đổi thang đo (dạng thập phân 5.23 - 5.43 thay vì số nguyên 11 - 84 bài báo).

## 4. Điểm Dừng Xin Ý Kiến Nhóm Sinh Viên (User Decision Checkpoint Trước Bước 01)

Để đảm bảo tuân thủ nghiêm ngặt **Quy tắc Số 2: MANDATORY ASK-FIRST PROTOCOL**, AI Agent xin ý kiến xác nhận từ bạn về 3 nội dung trọng tâm cho Bước 01 (Kiểm toán & Hợp nhất Dữ liệu):

1. **Về việc xử lý phạm vi dữ liệu giai đoạn 2025 (Sheet2)**:
   - **Phương án 1 (Khuyên dùng)**: Thực hiện hợp nhất bảng chuẩn 837 dòng (`2018Q1` – `2025Q3`). Khi phân tích và mô hình hóa có biến vĩ mô (`GDP`, `CPI`), sử dụng tập 756 dòng (`2018Q1` – `2024Q4`) làm tập chuẩn thống kê vĩ mô, và dùng 3 quý 2025 (`81 dòng`) làm tập kiểm thử ngoại suy (Out-of-Time Test Set) độc lập.
   - **Phương án 2**: Bổ sung số liệu `GDP` và `CPI` thực tế của Quý 1, 2, 3 năm 2025 từ Tổng cục Thống kê (GSO) để đồng nhất toàn bộ 837 dòng.
2. **Về việc xử lý 19 giá trị `NPL == 0.0`**:
   - Chuyển toàn bộ 19 ô `NPL == 0.0` vô lý (ngụy trang giá trị khuyết tại NAB, BVB, VAB, NVB) về `np.nan`.
   - Áp dụng phương pháp điền khuyết theo chuỗi thời gian của từng ngân hàng (`groupby('Bank').ffill()`). Với các quý đầu 2018 chưa có quá khứ, sẽ đối chiếu truy xuất từ các sheet BCTC gốc tương ứng trong file `Data.xlsx`.
3. **Xác nhận các chỉ số tài chính gốc**:
   - Xác nhận file không có chỉ số `NIM` và không tự ý bịa ra `NIM`.
   - Trích xuất `ROE`, `Size`, `Equity`, `Du no`, `HDV` từ `Sheet1` dựa trên kiểm chứng toán học 3 đẳng thức ($\ln(\text{Size})=\text{SIZE}$, $\text{Equity}/\text{Size}=\text{CAR}$, $\text{Du no}/\text{HDV}=\text{LDR}$).

---

## 5. Kết Luận Bước 00

- Trạng thái môi trường: **SẴN SÀNG (ALL PASSED)**.
- Cấu trúc thư mục: **ĐÃ KHỞI TẠO ĐẦY ĐỦ**.
- File dữ liệu gốc: `data/raw/Data.xlsx` đã được quét và đối chiếu toàn vẹn 13 sheets.
- Chờ phản hồi xác nhận từ nhóm người dùng để tiến hành thực thi Bước 01: `src/step_01_merge_and_audit.py`.
