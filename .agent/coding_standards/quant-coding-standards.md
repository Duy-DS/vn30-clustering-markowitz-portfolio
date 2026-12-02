# Quy chuẩn Mã nguồn Định lượng (Quantitative Coding Standards — VCM25)

1. **Chống Rò rỉ Dữ liệu Tương lai (*No Look-Ahead Bias*):**
   - Trong `backtesting.py`, `train_slice = returns.iloc[t - window : t]` và `test_slice = returns.iloc[t : t + step]` phải tách rời tuyệt đối về mặt thời gian.
   - `StandardScaler` hoặc phép tính $\mu, \Sigma$ chỉ được `fit` trên tập huấn luyện / cửa sổ quá khứ.
2. **Chuẩn hóa Kiểu & Tài liệu Hàm:**
   - Mọi hàm công khai trong `src/vcm25/` bắt buộc có **Type Hints** đầy đủ và **Docstring** chuẩn Google/NumPy style.
   - Sử dụng `contracts.py` để xác thực schema đầu vào/đầu ra (tên cột, không chứa `NaN`, tổng tỷ trọng $\sum w_i = 1$, $w_i \ge 0$).
3. **Tái lập Thực nghiệm (*Reproducibility*):**
   - Đặt cố định `random_state = 42` cho các thuật toán ngẫu nhiên (K-Means, PCA).
   - Mọi biểu đồ xuất ra `outputs/figures/` dùng độ phân giải `dpi=300` và tên file `snake_case` tiếng Anh.

