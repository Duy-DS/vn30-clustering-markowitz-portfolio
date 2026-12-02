# 03. Cơ sở Toán học Markowitz & Thiết lập Rolling Backtest

- **Dự án:** VCM25
- **Cấu hình liên kết:** `configs/backtest_config.yaml`

---

## 1. Mô hình Tối ưu hóa Danh mục Markowitz Mean-Variance

Cho $N = 29$ cổ phiếu với vector lợi suất kỳ vọng $\mu \in \mathbb{R}^N$ và ma trận hiệp phương sai $\Sigma \in \mathbb{R}^{N \times N}$ (được ước lượng từ chuỗi log return ngày và quy đổi năm hóa với $252$ ngày giao dịch).

Tập ràng buộc hợp lệ (thị trường cơ sở Việt Nam — không bán khống, đầu tư toàn phần):
$$\mathcal{W} = \left\{ w \in \mathbb{R}^N \;\middle|\; \sum_{i=1}^{N} w_i = 1, \quad w_i \ge 0 \;\; \forall i \right\}$$

### 1.1. Chiến lược 1: GMV Phòng thủ (*Global Minimum Variance*)
$$\min_{w \in \mathcal{W}} \; w^T \Sigma w$$
- Tối thiểu hóa phương sai danh mục mà không phụ thuộc vào ước lượng $\mu$, giảm thiểu sai số ước lượng (*estimation error*).

### 1.2. Chiến lược 2: Max Sharpe Tấn công (*Maximum Sharpe Ratio / Target Return*)
$$\max_{w \in \mathcal{W}} \; \frac{w^T \mu - r_f}{\sqrt{w^T \Sigma w}}$$
- Khi giải dưới dạng bài toán lồi `cvxpy`, có thể tối thiểu hóa $w^T \Sigma w$ với ràng buộc lợi suất mục tiêu $w^T \mu \ge R_{\text{target}}$ (ví dụ `14%/năm`), hoặc chuẩn hóa biến phụ theo chuyển đổi Charnes–Cooper để tìm danh mục tiếp tuyến có Sharpe Ratio cao nhất.

### 1.3. Chiến lược Đối chiếu: Equal-Weight ($1/N$)
$$w_i = \frac{1}{N} = \frac{1}{29} \quad \forall i$$

---

## 2. Giao thức Kiểm định Rolling Out-of-Sample Backtest (`500d / 20d`)

Để loại bỏ hoàn toàn **Look-Ahead Bias** vốn tồn tại trong *In-sample Static Backtest*:

1. **Cửa sổ ước lượng (*Estimation Window*):** $W = 500$ ngày giao dịch quá khứ $[t - 500, t)$.
2. **Chu kỳ tái cân bằng (*Rebalancing / Holding Period*):** $H = 20$ ngày giao dịch tiếp theo $[t, t + 20)$.
3. **Vòng lặp Walk-Forward:**
   - Tại mỗi mốc tái cân bằng $t \in \{500, 520, 540, \dots\}$:
     - Ước lượng $\mu_t, \Sigma_t$ **chỉ** trên đoạn $[t - 500, t)$.
     - Giải tối ưu Markowitz để thu được tỷ trọng $w_t^{\text{GMV}}$ và $w_t^{\text{MaxSharpe}}$.
     - Áp dụng tỷ trọng $w_t$ cho đoạn ngoài mẫu $[t, t + 20)$ để ghi nhận chuỗi lợi suất thực tế.
4. **Chỉ số Đánh giá & Đối chiếu:**
   - Annualized Return, Annualized Volatility, Sharpe Ratio, Max Drawdown (MDD), Downside Risk.
   - So sánh trực tiếp giữa **GMV Phòng thủ**, **Max Sharpe Tấn công**, **Equal-Weight ($1/N$)** và chỉ số thị trường **VN-Index / VN30-Index**.

