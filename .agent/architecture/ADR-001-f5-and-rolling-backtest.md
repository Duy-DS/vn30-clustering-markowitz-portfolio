# ADR-001: Lựa chọn Kịch bản Đặc trưng F5 và Thiết lập Rolling Out-of-Sample Backtest (500d/20d)

- **Trạng thái:** Accepted
- **Dự án:** VCM25

## Bối cảnh
Dự án khảo sát 5 kịch bản đặc trưng (`F1`–`F5`) cho bài toán phân cụm rổ cổ phiếu VN30 (29 mã sau khi loại `SSB`) và đánh giá hiệu quả tối ưu hóa danh mục Markowitz Mean-Variance giai đoạn `2020-01-01` – `2025-11-30`.

## Quyết định
1. **Kịch bản phân cụm lõi (`F5 — Hybrid Approach`):** Sử dụng không gian 4 chiều `Return`, `Volatility`, `Beta`, `Avg_Correlation` chuẩn hóa Z-score (`StandardScaler`), phân cụm với số cụm tối ưu $k = 4$ (K-Means & Hierarchical Ward linkage).
2. **Kiểm định Out-of-Sample (`500d / 20d`):** Sử dụng *Walk-Forward Rolling Window* với cửa sổ ước lượng `500` ngày giao dịch (~2 năm) và chu kỳ tái cân bằng `20` ngày giao dịch (~1 tháng), so sánh **GMV Phòng thủ**, **Max Sharpe Tấn công**, **Equal-Weight (1/N)** và **VN-Index / VN30-Index**.

## Hệ quả
- Triệt tiêu *look-ahead bias* vốn xuất hiện trong kiểm định tĩnh (*In-sample static backtest*).
- Tách rời các tham số thực nghiệm vào `configs/clustering_scenarios.yaml` và `configs/backtest_config.yaml`.

