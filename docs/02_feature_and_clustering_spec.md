# 02. Đặc tả Kỹ thuật Đặc trưng & Phân cụm (Feature Engineering & Clustering Spec)

- **Dự án:** VCM25
- **Cấu hình liên kết:** `configs/clustering_scenarios.yaml`
- **Tập dữ liệu đầu vào:** 29 mã cổ phiếu VN30 (`data/features/`)

---

## 1. Năm Kịch bản Đặc trưng (F1–F5)

Trước khi đưa vào thuật toán phân cụm, mọi đặc trưng dạng bảng đều được chuẩn hóa Z-score bằng `StandardScaler` ($z = \frac{x - \mu}{\sigma}$) để loại bỏ chênh lệch thang đo.

| Kịch bản | Tệp dữ liệu (`data/features/`) | Không gian Đặc trưng (Cột thực tế) | Số chiều |
| :--- | :--- | :--- | :---: |
| **F1 — Risk–Return Profile** | `F1_RiskReturn_Features.csv` | `Ann_Return`, `Ann_Volatility`, `Sharpe_Ratio`, `Max_Drawdown`, `Downside_Risk` | 5 |
| **F2 — Systematic Risk Focus** | `F2_Volatility_Beta_Features.csv` | `Volatility`, `Beta` | 2 |
| **F3 — Correlation Structure** | `F3_KMean_Features.csv`, `F3_Distance_Matrix_Features.csv` | Ma trận tương quan Pearson $29 \times 29$ (K-Means) & Ma trận khoảng cách $29 \times 29$ (Hierarchical) | 29 |
| **F4 — Technical Behavior** | `F4_Technical_Features.csv` | `Trend_Bias`, `RSI`, `BB_Width`, `Norm_ATR` | 4 |
| **F5 — Hybrid Approach (Tối ưu)** | `F5_Combined_Features.csv` | `Return`, `Volatility`, `Beta`, `Avg_Correlation` | 4 |

---

## 2. Thuật toán & Đánh giá Chất lượng Phân cụm

- **K-Means (`random_state=42`, `n_init=10`):** Khảo sát số cụm $k \in \{2, 3, \dots, 9\}$, đánh giá bằng **Inertia (Elbow Method)** và **Silhouette Score**.
- **Hierarchical Clustering:** Sử dụng liên kết **Ward linkage** với khoảng cách Euclidean (hoặc ma trận khoảng cách tương quan cho F3), trực quan hóa bằng **Dendrogram**.
- **Trực quan hóa Giảm chiều:** Sử dụng **PCA** (2D và 3D) để kiểm tra độ tách biệt cụm trên không gian chính.

---

## 3. Cấu trúc Kịch bản Tối ưu F5 ($k = 4$)

Kịch bản **F5 (`Return`, `Volatility`, `Beta`, `Avg_Correlation`)** kết hợp đầy đủ 4 khía cạnh: sinh lời, rủi ro tổng thể, độ nhạy thị trường ($\beta$ so với VN-Index) và mức độ đồng biến trung bình với phần còn lại của rổ VN30.

Với số cụm tối ưu **$k = 4$**, các cổ phiếu VN30 được phân tách thành 4 nhóm hành vi rõ rệt (phục vụ kiểm soát rủi ro tập trung và phân bổ danh mục ở tầng Markowitz):
- Nhóm tăng trưởng / rủi ro cao – biến động mạnh
- Nhóm cân bằng trung bình – cốt lõi thị trường
- Nhóm đặc thù tương quan thấp / biến động riêng
- Nhóm phòng thủ – biến động và $\beta$ thấp

*(Kết quả gán nhãn cụm chi tiết cho 29 mã được xuất và đối chứng tại `outputs/tables/`.)*

