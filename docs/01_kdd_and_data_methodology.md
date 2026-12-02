# 01. Đặc tả Dữ liệu & Quy trình KDD (KDD & Data Methodology)

- **Dự án:** VCM25 — VN30 Portfolio Optimization via Behavioral Clustering & Markowitz Mean-Variance
- **Cấu hình liên kết:** `configs/data_config.yaml`

---

## 1. Nguồn Dữ liệu & Phạm vi Khảo sát

| Tập dữ liệu | Đường dẫn chuẩn | Số quan sát | Số cột | Nội dung |
| :--- | :--- | :---: | :---: | :--- |
| **VN30 OHLCV Thô** | `data/raw/vn30_stock_data.csv` | `43,932` | `7` | Giá ngày (`time, open, high, low, close, volume, symbol`) cho 30 mã VN30 (`2020-01-02` – `2025-11-28`, 1.476 ngày giao dịch) |
| **Chỉ số Chuẩn** | `data/raw/VNIndex_VN30Index_data.csv` | `2,952` | `7` | Dữ liệu ngày của `VNINDEX` và `VN30` (`time, symbol, open, high, low, close, volume`) |
| **Lưu trữ VN100** | `data/raw/archive_vn100/` | — | `7` | Lưu trữ 2 tập dữ liệu thử nghiệm VN100 (`vn100_stock_data_18_25.csv`, `vn100_stock_data_20_25.csv`), không dùng trong pipeline chính |

- **Nguồn thu thập:** `vnstock` (giá điều chỉnh cổ tức & chia tách) và đối chiếu qua `yFinance`.
- **Giả định Survivorship Bias:** Danh sách thành phần rổ VN30 được cố định tại thời điểm chốt **30/11/2025** cho toàn bộ giai đoạn 2020–2025.

---

## 2. Quy trình Tiền xử lý Dữ liệu (`clean_ohlcv.csv`)

Theo quy trình tiền xử lý tại `src/vcm25/preprocessing.py` và log đối chứng `docs/reports/eda_after_preprocess_v1.md`:

1. **Loại bỏ mã thiếu dữ liệu hệ thống (`SSB`):**
   - `SSB` không có đủ lịch sử giao dịch từ đầu năm 2020, gây khuyết nghiêm trọng ma trận lợi suất đồng bộ.
   - Rổ cổ phiếu thu gọn từ 30 xuống **29 mã**:
     `ACB, BCM, BID, CTG, DGC, FPT, GAS, GVR, HDB, HPG, LPB, MBB, MSN, MWG, PLX, SAB, SHB, SSI, STB, TCB, TPB, VCB, VHM, VIB, VIC, VJC, VNM, VPB, VRE`.
2. **Loại bỏ trùng lặp & Kiểm tra logic OHLC:**
   - Kiểm tra trùng lặp toàn dòng và cặp `(date, symbol)`.
   - Loại bỏ **2 dòng** vi phạm logic `low <= min(open, close)`.
3. **Đồng bộ hóa lịch giao dịch:**
   - Xử lý giá trị thiếu cục bộ bằng Forward Fill / Backward Fill.
   - Loại bỏ **40 ngày** giao dịch không đủ 29 mã để bảo đảm ma trận cân bằng tuyệt đối.
4. **Chính sách Ngoại lai (*Outliers*):**
   - Phát hiện và gắn cờ **417 outliers** biên độ giá / khối lượng nhưng **giữ nguyên** trong tập dữ liệu sạch để bảo toàn biến động thực tế của thị trường (giai đoạn COVID-19 2020–2021, điều chỉnh 2022).

---

## 3. Sản phẩm Đầu ra Sau Tiền xử lý (`data/processed/`)

- `clean_ohlcv.csv`: **41,644 dòng × 29 mã × 1,436 ngày giao dịch** (`0` giá trị `NaN`).
- `return_matrix_clean.csv`: Ma trận lợi suất log ngày $r_{t,i} = \ln(P_{t,i} / P_{t-1,i})$ kích thước $(1435 \times 29)$.
- `cov_matrix.csv` & `corr_matrix.csv`: Ma trận hiệp phương sai và tương quan Pearson $(29 \times 29)$.
- `distance_matrix.csv`: Ma trận khoảng cách dựa trên tương quan $d_{ij} = \sqrt{2(1 - \rho_{ij})}$ hoặc $1 - |\rho_{ij}|$.

