# TÀI LIỆU ĐẶC TẢ DỰ ÁN (PROJECT SPECIFICATION)

**Tối ưu hóa danh mục đầu tư bằng thuật toán phân cụm và Markowitz với dữ liệu cổ phiếu VN30 giai đoạn 2020–2025**  
*(VN30 Portfolio Optimization via Unsupervised Clustering & Markowitz Mean-Variance)*

---

## 1. Thông tin Hành chính & Tổng quan Dự án (Project Metadata & Overview)

| Thuộc tính | Thông tin chi tiết |
| :--- | :--- |
| **Tên đề tài (Tiếng Việt)** | Tối ưu hóa danh mục đầu tư bằng thuật toán phân cụm và Markowitz với dữ liệu cổ phiếu VN30 giai đoạn 2020–2025 |
| **Tên đề tài (Tiếng Anh)** | VN30 Portfolio Optimization via Clustering & Markowitz Mean-Variance (2020–2025) |
| **Bối cảnh thực hiện** | Đồ án môn học Khai phá dữ liệu (Data Mining) — Trường Đại học Sài Gòn (SGU), năm 2025 |
| **Giảng viên hướng dẫn & Nhóm thực hiện** | *(Thông tin hành chính được quản lý theo hồ sơ học phần; mã nguồn tác giả chính: `Duy-DS`)* |
| **Kho lưu trữ (Repository)** | `vn30-clustering-markowitz-portfolio` (nhánh tái cấu trúc: `refactor/quant-portfolio-structure`, bản lưu trữ gốc: `archive/v1-original-coursework`) |
| **Môi trường thực thi chuẩn** | Python `>=3.11,<3.12` (quản lý phụ thuộc bằng `uv` / `pyproject.toml`) |

### Mục tiêu cốt lõi
Dự án xây dựng một quy trình nghiên cứu định lượng đầu-cuối (end-to-end quantitative research pipeline) kết hợp **Khai phá dữ liệu (Phân cụm không giám sát)** và **Lý thuyết Danh mục Hiện đại (Modern Portfolio Theory — Markowitz Mean-Variance)** trên rổ cổ phiếu vốn hóa lớn **VN30** (HOSE). Mục tiêu gồm:
1. Khám phá cấu trúc tương quan và hành vi rủi ro–lợi suất của các cổ phiếu VN30 trong giai đoạn 2020–2025 thông qua 5 bộ đặc trưng định lượng (`F1`–`F5`).
2. Ứng dụng các thuật toán phân cụm (**K-Means** và **Hierarchical Clustering — Ward linkage**) để nhận diện các nhóm cổ phiếu đồng biến, làm cơ sở đa dạng hóa danh mục và hạn chế rủi ro tập trung.
3. Xây dựng và tối ưu hóa các chiến lược danh mục Markowitz (**GMV Phòng thủ** và **Max Sharpe Tấn công**) dưới ràng buộc thực tế không bán khống.
4. Kiểm định hiệu quả thực tế không thiên lệch nhìn trước (*no look-ahead bias*) thông qua **Rolling Out-of-Sample Backtest** (cửa sổ ước lượng 500 ngày giao dịch, tái cân bằng mỗi 20 ngày giao dịch), đối chiếu với danh mục **Equal-Weight ($1/N$)** và chỉ số thị trường (**VN-Index / VN30-Index**).

---

## 2. Đặt vấn đề & Câu hỏi Nghiên cứu (Problem Statement & Research Questions)

### 2.1. Hạn chế của mô hình Markowitz truyền thống
Mô hình Trung bình – Phương sai (Mean-Variance Optimization) của Harry Markowitz là nền tảng của quản trị danh mục hiện đại, nhưng khi áp dụng trực tiếp trên dữ liệu cổ phiếu thực tế thường gặp hai vấn đề nghiêm trọng:
- **Độ nhạy với sai số ước lượng (*Estimation Error*):** Vector lợi suất kỳ vọng ($\mu$) và ma trận hiệp phương sai ($\Sigma$) ước lượng từ mẫu lịch sử chứa nhiều nhiễu, dẫn đến các nghiệm tối ưu cực đoan và thiếu ổn định khi kiểm định *out-of-sample* (hiện tượng *overfitting* dữ liệu quá khứ).
- **Rủi ro tập trung (*Concentration Risk*):** Trên thị trường Việt Nam, rổ VN30 có tỷ trọng lớn nhóm Ngân hàng, Bất động sản và các cổ phiếu có tương quan cao. Tối ưu hóa thuần túy dễ dồn tỷ trọng quá mức vào một số ít mã hoặc một nhóm ngành hẹp, làm suy giảm hiệu quả đa dạng hóa thực chất.

### 2.2. Vai trò của Phân cụm đa chiều
Phân cụm không giám sát trên không gian đặc trưng tài chính đa chiều (lợi suất, độ biến động, rủi ro hệ thống $\beta$, tương quan trung bình, chỉ báo kỹ thuật) giúp:
- Gom nhóm các cổ phiếu có cấu trúc rủi ro–lợi suất và hành vi giá tương đồng một cách khách quan từ dữ liệu (*data-driven*), không phụ thuộc cứng nhắc vào phân ngành hành chính.
- Cung cấp cấu trúc phân bổ theo cụm (*Cluster Caps* hoặc đại diện cụm) nhằm kiểm soát rủi ro tập trung và giảm độ nhạy quá khớp của bộ tối ưu Markowitz.

### 2.3. Câu hỏi nghiên cứu (Research Questions)
1. **RQ1 (Đặc trưng & Cấu trúc cụm):** Trong 5 kịch bản đặc trưng (`F1`–`F5`), không gian đặc trưng nào và thuật toán phân cụm nào (K-Means vs. Hierarchical Ward) tạo ra các cụm cổ phiếu tách biệt rõ ràng và giàu ý nghĩa tài chính nhất trên rổ VN30?
2. **RQ2 (Hiệu quả In-Sample vs. Out-of-Sample):** Các danh mục tối ưu Markowitz (**GMV Phòng thủ**, **Max Sharpe Tấn công**) có duy trì được hiệu quả điều chỉnh theo rủi ro (Sharpe Ratio) khi chuyển từ kiểm định tĩnh (*In-sample*) sang kiểm định cuốn chiếu (*Rolling Out-of-Sample 500d/20d*) hay không?
3. **RQ3 (So sánh Benchmark):** Chiến lược Markowitz kết hợp phân cụm có vượt trội so với danh mục phân bổ đều **Equal-Weight ($1/N$)** và chỉ số chuẩn **VN-Index / VN30-Index** về tỷ suất sinh lợi, độ biến động và mức sụt giảm tối đa (*Max Drawdown*) hay không?

---

## 3. Phạm vi Dự án & Các Giả định Tài chính (Scope, Constraints & Assumptions)

### 3.1. Trong phạm vi (In-Scope)
- **Tập tài sản:** Rổ 30 cổ phiếu **VN30** niêm yết trên sàn HOSE (sau bước tiền xử lý còn **29 mã** có độ phủ dữ liệu đầy đủ).
- **Khung thời gian:** Từ **01/01/2020 đến 30/11/2025** (dữ liệu giao dịch thực tế từ `2020-01-02` đến `2025-11-28`).
- **Thuật toán cốt lõi:** Phân cụm không giám sát (**K-Means**, **Hierarchical Clustering với Ward linkage**), Tối ưu hóa lồi **Markowitz Mean-Variance** (**GMV**, **Max Sharpe**), và kiểm định **Rolling Out-of-Sample Backtest**.
- **Đối chiếu chuẩn (*Benchmarks*):** Danh mục **Equal-Weight ($1/N$)**, chỉ số **VN-Index** và **VN30-Index**.

### 3.2. Ngoài phạm vi (Out-of-Scope)
- Chưa mô hình hóa chi phí giao dịch (phí môi giới, thuế chuyển nhượng, trượt giá/*slippage*) và tác động thanh khoản (*market impact*) trong quá trình tái cân bằng.
- Không sử dụng các mô hình học sâu hoặc học có giám sát dự báo giá/lợi suất chuỗi thời gian (như **LSTM**, **Random Forest**) trong kiến trúc lõi (các hướng này được ghi nhận tại Mục 8 — *Future Roadmap*).

### 3.3. Ràng buộc & Giả định Thị trường
- **Không bán khống (*No Short-Selling*):** $w_i \ge 0$ với mọi cổ phiếu $i$ (phù hợp quy định giao dịch cơ sở trên thị trường chứng khoán Việt Nam).
- **Đầu tư toàn phần (*Fully Invested*):** $\sum_{i=1}^{N} w_i = 1$.
- **Cố định rổ cổ phiếu (*Survivorship Bias*):** Danh sách VN30 được cố định tại thời điểm chốt **30/11/2025** cho toàn bộ giai đoạn 2020–2025, chưa tái lập thành phần rổ lịch sử qua từng kỳ cơ cấu của HOSE.
- **Lợi suất & Quy ước năm hóa:** Sử dụng lợi suất ngày (log return $r_t = \ln(P_t / P_{t-1})$) và giả định 252 ngày giao dịch/năm khi quy đổi chỉ số năm hóa (*annualization*).

---

## 4. Đặc tả Dữ liệu & Quy trình Tiền xử lý (Data Specification & KDD Pipeline)

### 4.1. Nguồn dữ liệu
- **Dữ liệu cổ phiếu:** Giá lịch sử ngày (OHLCV đã điều chỉnh cổ tức và chia tách) thu thập qua thư viện `vnstock` và đối chiếu qua `yFinance`.
- **Dữ liệu chỉ số chuẩn:** Dữ liệu ngày của `VNINDEX` và `VN30` lưu tại `Data_raw/VNIndex_VN30Index_data.csv` (2.952 quan sát × 7 thuộc tính).

### 4.2. Lược đồ dữ liệu (Data Schema)
- **Tập dữ liệu thô (`Data_raw/vn30_stock_data.csv` & `vn30-ver1/data/raw/vn30_stock_data.csv`):**
  - Kích thước: **43.932 quan sát × 7 thuộc tính** (`time`, `open`, `high`, `low`, `close`, `volume`, `symbol`), bao phủ 30 mã VN30 trên 1.476 ngày giao dịch.
- **Tập dữ liệu sạch sau tiền xử lý (`vn30-ver1/data/processed/clean_ohlcv.csv`):**
  - Kích thước: **41.644 quan sát × 29 mã × 1.436 ngày giao dịch** (`2020-01-02` đến `2025-11-28`), hoàn toàn cân bằng (mỗi ngày giao dịch có đủ 29 mã, `0` giá trị `NaN`).

### 4.3. Quy trình làm sạch & Chuẩn hóa (KDD Preprocessing Rules)
Theo ghi nhận thực tế trong `vn30-ver1/notebooks/02_preprocess.ipynb` và `vn30-ver1/reports/preprocess/preprocessing_report.json`:
1. **Loại bỏ mã thiếu dữ liệu hệ thống:** Loại bỏ **`SSB`** do không đủ độ phủ lịch sử từ đầu năm 2020, thu gọn rổ từ 30 xuống **29 mã**:
   `ACB, BCM, BID, CTG, DGC, FPT, GAS, GVR, HDB, HPG, LPB, MBB, MSN, MWG, PLX, SAB, SHB, SSI, STB, TCB, TPB, VCB, VHM, VIB, VIC, VJC, VNM, VPB, VRE`.
2. **Kiểm tra trùng lặp & Vi phạm logic OHLC:** Kiểm tra trùng lặp theo cặp `(date, symbol)`; loại bỏ 2 dòng vi phạm quy tắc `low <= min(open, close)`.
3. **Xử lý dữ liệu thiếu & Ngày không đồng bộ:** Áp dụng *Forward Fill* / nội suy cho các điểm khuyết cục bộ và loại bỏ 40 ngày giao dịch không đủ cả 29 mã để bảo đảm ma trận lợi suất đồng bộ $(1436 \times 29)$.
4. **Xử lý giá trị ngoại lai (*Outliers*):** Gắn cờ 417 điểm ngoại lai theo biên độ giá và khối lượng để theo dõi nhưng **không loại bỏ**, nhằm giữ nguyên biến động thực tế của thị trường (ví dụ giai đoạn COVID-19 2020–2021 và điều chỉnh 2022).
5. **Điều chỉnh giá & Chuẩn hóa đặc trưng:** Sử dụng giá đóng cửa điều chỉnh cổ tức/chia tách để tính chuỗi lợi suất; áp dụng chuẩn hóa **Z-score (`StandardScaler`)** trước khi đưa vào thuật toán phân cụm nhằm triệt tiêu sự khác biệt về đơn vị đo.

---

## 5. Kiến trúc Giải pháp & Thiết kế Thực nghiệm (System Architecture & Experimental Design)

### 5.1. Sơ đồ luồng xử lý đầu-cuối (End-to-End Pipeline)

```mermaid
flowchart LR
    A["1. Thu thập Dữ liệu<br/>(vnstock / yFinance)<br/>43,932 rows × 7 cols"] --> B["2. Tiền xử lý & Làm sạch<br/>Loại SSB (29 mã), OHLC check,<br/>Log Return, StandardScaler"]
    B --> C["3. Trích xuất Đặc trưng<br/>5 Kịch bản (F1–F5)<br/>29 × d Feature Matrices"]
    C --> D["4. Phân cụm Không giám sát<br/>K-Means & Hierarchical (Ward)<br/>Kịch bản tối ưu: F5 (k = 4)"]
    D --> E["5. Tối ưu hóa Markowitz<br/>GMV Phòng thủ & Max Sharpe<br/>w >= 0, sum(w) = 1"]
    E --> F["6. Kiểm định & Đối chiếu<br/>In-sample & Rolling Backtest (500d/20d)<br/>vs Equal-Weight (1/N), VN-Index, VN30"]
```

### 5.2. Đặc tả 5 Kịch bản Đặc trưng (Feature Scenarios F1–F5)
Toàn bộ các tập đặc trưng được lưu trong `Data_prepared_VN30/` với **29 dòng** tương ứng 29 mã cổ phiếu:

| Kịch bản | Tên tệp dữ liệu | Các cột đặc trưng thực tế | Mục tiêu phân tích |
| :--- | :--- | :--- | :--- |
| **F1 — Risk–Return Profile** | `F1_RiskReturn_Features.csv` | `Ann_Return`, `Ann_Volatility`, `Sharpe_Ratio`, `Max_Drawdown`, `Downside_Risk` | Phân nhóm theo hiệu quả sinh lời và rủi ro sụt giảm toàn diện |
| **F2 — Systematic Risk Focus** | `F2_Volatility_Beta_Features.csv` | `Volatility`, `Beta` | Phân tách cổ phiếu phòng thủ ($\beta$ thấp) và cổ phiếu nhạy thị trường ($\beta$ cao) |
| **F3 — Correlation Structure** | `F3_KMean_Features.csv` & `F3_Distance_Matrix_Features.csv` | Ma trận tương quan Pearson $29 \times 29$ (cho K-Means) & Ma trận khoảng cách $29 \times 29$ (cho Hierarchical) | Nhóm cổ phiếu dựa trực tiếp trên cấu trúc đồng biến chuỗi lợi suất |
| **F4 — Technical Behavior** | `F4_Technical_Features.csv` | `Trend_Bias`, `RSI`, `BB_Width`, `Norm_ATR` | Phân cụm theo động lượng, trạng thái quá mua/quá bán và biến động kỹ thuật |
| **F5 — Hybrid Approach (Tối ưu)** | `F5_Combined_Features.csv` | `Return`, `Volatility`, `Beta`, `Avg_Correlation` | Kết hợp đa chiều lợi suất, rủi ro tổng thể, rủi ro hệ thống và mức độ tương quan trung bình với số cụm tối ưu **$k = 4$** |

### 5.3. Mô hình Toán học Tối ưu hóa Markowitz
Với vector lợi suất kỳ vọng $\mu \in \mathbb{R}^N$ và ma trận hiệp phương sai $\Sigma \in \mathbb{R}^{N \times N}$ ($N = 29$), bài toán tìm vector tỷ trọng $w = (w_1, \dots, w_N)^T$ thỏa mãn tập ràng buộc cơ bản $\mathcal{W} = \{ w \in \mathbb{R}^N : \sum_{i=1}^N w_i = 1, \; w_i \ge 0 \}$ (và có thể bổ sung ràng buộc trần tỷ trọng theo cụm *Cluster Caps*):

1. **Danh mục Phương sai Tối thiểu Toàn cục (GMV — Phòng thủ):**
   $$\min_{w \in \mathcal{W}} \; w^T \Sigma w$$
   Tập trung tối thiểu hóa độ biến động danh mục, không phụ thuộc vào ước lượng lợi suất kỳ vọng $\mu$.

2. **Danh mục Tối đa hóa Sharpe Ratio (Max Sharpe — Tấn công):**
   $$\max_{w \in \mathcal{W}} \; \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}}$$
   *(hoặc bài toán tương đương trên đường biên hiệu quả nhằm tối thiểu hóa $w^T \Sigma w$ với ràng buộc lợi suất mục tiêu $w^T \mu \ge R_{\text{target}}$)*.

---

## 6. Tiêu chuẩn Đánh giá & Kế hoạch Kiểm định (Evaluation Metrics & Backtesting Protocol)

### 6.1. Chỉ số Đánh giá Phân cụm
- **Inertia (Within-Cluster Sum of Squares — Elbow Method):** Xác định điểm gãy suy giảm phương sai nội cụm.
- **Silhouette Score:** Đo lường mức độ gắn kết nội cụm so với độ tách biệt liên cụm (lựa chọn cấu hình tối ưu trên `F5` với $k = 4$).
- **PCA Explained Variance & Dendrogram:** Giảm chiều bằng PCA để trực quan hóa ranh giới cụm trên không gian 2D và kiểm tra cấu trúc phân cấp với *Ward linkage*.

### 6.2. Chỉ số Hiệu quả Danh mục
- **Annualized Return:** Lợi suất kỳ vọng quy đổi theo năm.
- **Annualized Volatility:** Độ lệch chuẩn lợi suất quy đổi theo năm ($\sigma_{\text{ann}} = \sigma_{\text{daily}} \times \sqrt{252}$).
- **Sharpe Ratio:** Tỷ suất sinh lợi vượt trội trên mỗi đơn vị rủi ro tổng thể.
- **Max Drawdown (MDD):** Mức sụt giảm tài sản ròng (NAV) lớn nhất từ đỉnh xuống đáy trong giai đoạn kiểm định.
- **Downside Risk:** Độ lệch chuẩn của các phiên lợi suất âm (đo lường rủi ro giảm giá).

### 6.3. Hai chế độ Kiểm định (Backtesting Protocol)
1. **In-Sample Static Backtest (`07_backtest_static_portfolio.ipynb`):** Đánh giá nghiệm tối ưu tĩnh từ toàn bộ chuỗi dữ liệu nhằm kiểm chứng tính đúng đắn của bộ giải lồi và ghi nhận giới hạn *look-ahead bias*.
2. **Rolling Out-of-Sample Backtest (`08_backtest_rolling_markowitz.ipynb`):** Thiết lập *Walk-Forward Optimization* không thiên lệch nhìn trước:
   - **Cửa sổ ước lượng (*Estimation Window*):** `WINDOW_SIZE = 500` ngày giao dịch (~2 năm dữ liệu quá khứ để ước lượng $\mu_t, \Sigma_t$ và giải bài toán tối ưu).
   - **Chu kỳ tái cân bằng (*Rebalancing / Holding Period*):** `HOLDING_PERIOD = 20` ngày giao dịch (~1 tháng nắm giữ ngoài mẫu).
   - **Đối tượng so sánh:** **GMV Phòng thủ**, **Max Sharpe Tấn công**, **Equal-Weight ($1/N$)** và chỉ số chuẩn **VN-Index / VN30-Index**.

---

## 7. Công nghệ Sử dụng & Cấu trúc Mã nguồn (Tech Stack & Repository Structure)

### 7.1. Thư viện & Công cụ (theo `vn30-ver1/pyproject.toml`)
- **Ngôn ngữ & Môi trường:** Python `>=3.11,<3.12`, `jupyterlab>=4.0`, `ipykernel>=6.0`.
- **Xử lý dữ liệu & Tính toán số:** `pandas>=2.0,<3.0`, `numpy>=1.24,<2.0`, `scipy>=1.10,<2.0`.
- **Học máy & Tối ưu hóa lồi:** `scikit-learn>=1.3,<2.0` (K-Means, Hierarchical Clustering, StandardScaler, PCA, Silhouette), `cvxpy>=1.7.5` (giải bài toán Markowitz).
- **Dữ liệu chứng khoán Việt Nam:** `vnstock>=0.2.9` (kèm `yFinance` đối chiếu).
- **Trực quan hóa & Tiện ích:** `matplotlib>=3.7,<4.0`, `tqdm>=4.65`, `rich>=13.0`.
- **Công cụ phát triển (`dev`):** `black>=23.0`, `ruff>=0.1.0`, `pytest>=7.4`.

### 7.2. Cấu trúc Thư mục Worktree Hiện tại
- `docs/00_project_specification.md`: Tài liệu đặc tả dự án chuẩn hóa.
- `Data_raw/`: Dữ liệu thô (`vn30_stock_data.csv`, `VNIndex_VN30Index_data.csv`, `vn100_stock_data_*.csv`).
- `Data_prepared_VN30/`: 6 tệp đặc trưng đã chuẩn bị cho 5 kịch bản (`F1_RiskReturn_Features.csv`, `F2_Volatility_Beta_Features.csv`, `F3_Distance_Matrix_Features.csv`, `F3_KMean_Features.csv`, `F4_Technical_Features.csv`, `F5_Combined_Features.csv`).
- `Charts/` & `*.ipynb` (ở thư mục gốc): Các notebook thử nghiệm ban đầu (`get_data_*.ipynb`, `EDA_VN30_*.ipynb`, `PreProcessing_VN30_*.ipynb`, `Clustering_1st..7th.ipynb`, `Optimize_proportions_1st.ipynb`).
- `vn30-ver1/`: Không gian làm việc pipeline chuẩn hóa gồm:
  - `pyproject.toml`, `uv.lock`, `FINAL_REPORT.md`
  - `data/raw/` & `data/processed/` (`clean_ohlcv.csv`, `return_matrix_clean.csv`, `cov_matrix.csv`, `corr_matrix.csv`, `distance_matrix.csv`, `ticker_clusters*.csv`, `portfolio_weights_*.csv`)
  - `notebooks/`: Chuỗi 9 notebook tuần tự từ `00_download_data.ipynb` đến `08_backtest_rolling_markowitz.ipynb`
  - `reports/`: Báo cáo và biểu đồ phân tích (`eda/EDA_REPORT.md`, `eda_after_preprocess/EDA_AFTER_PREPROCESS_REPORT.md`, `preprocess/preprocessing_report.json`).

---

## 8. Rủi ro, Hạn chế & Hướng Phát triển (Limitations & Future Roadmap)

### 8.1. Rủi ro & Hạn chế hiện tại
- **Survivorship Bias:** Cố định rổ 29 mã VN30 theo danh sách tại thời điểm chốt 30/11/2025, chưa mô phỏng việc thêm/loại cổ phiếu qua các kỳ review lịch sử của HOSE.
- **Sai số ước lượng tham số:** Dùng trung bình mẫu và ma trận hiệp phương sai mẫu trong cửa sổ 500 ngày vẫn chịu ảnh hưởng khi thị trường chuyển pha đột ngột (*regime shift*).
- **Giả định không ma sát thị trường:** Chưa khấu trừ phí giao dịch, thuế và chi phí tác động giá khi tái cân bằng mỗi 20 ngày giao dịch.

### 8.2. Hướng Phát triển (Future Roadmap)
1. **Mô hình hóa chi phí thực tế:** Tích hợp phí giao dịch, thuế và ràng buộc giới hạn *turnover* vào hàm mục tiêu Markowitz.
2. **Cải thiện ước lượng $\Sigma$ và $\mu$:** Áp dụng kỹ thuật co rút ma trận hiệp phương sai (*Ledoit-Wolf Shrinkage*) hoặc mô hình **Black-Litterman**.
3. **Mở rộng dữ liệu & Thuật toán:** Kết hợp các biến vĩ mô (lãi suất, tỷ giá, lạm phát) và thử nghiệm các mô hình dự báo chuỗi thời gian / học sâu (**LSTM**, **Random Forest**) để cung cấp tín hiệu lợi suất kỳ vọng cho tầng tối ưu hóa danh mục.
4. **Tái cấu trúc mã nguồn sản phẩm:** Tách logic dùng chung từ các notebook sang các module Python tái sử dụng được (`src/`), kèm bộ kiểm thử tự động (`pytest`).

