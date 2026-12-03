# AGENTS.md — Quy tắc Vận hành Repository VCM25

## 1. Định danh Dự án
- **Mã dự án:** `VCM25`
- **Tên đầy đủ:** VN30 Portfolio Optimization via Behavioral Clustering & Markowitz Mean-Variance (2020–2025)
- **Kiến trúc:** `src-layout` (`src/vcm25/`), quản lý cấu hình qua `configs/*.yaml`, môi trường Python `>=3.11,<3.12` quản lý bởi `uv`.

---

## 2. Quy tắc Git & Nhánh (Branching & Commits)
- **Nhánh lưu trữ bất biến:** `archive/v1-original-coursework` — **Tuyệt đối không** chỉnh sửa hay force-push lên nhánh này hoặc `main`.
- **Quy ước đặt tên nhánh làm việc mới:**
  ```text
  [feat|exp|refactor|docs]/VCM25_<TaskID>_<mô-tả-ngắn-kebab-case>
  ```
  Ví dụ: `feat/VCM25_T0101_add-ledoit-wolf-shrinkage`, `docs/VCM25_T0203_update-f5-spec`.
- **Quy ước Commit (Conventional Commits):**
  `chore(...)`, `feat(...)`, `refactor(...)`, `docs(...)`, `test(...)`, `exp(...)`. Chia commit theo từng pha/tác vụ nguyên tử (atomic commits).

---

## 3. Quy tắc Quản trị Tài liệu, Log & TaskID
- **Định dạng TaskID:** `T<Phase><Index>_YYMMDD_HHMM` (hoặc `T0101_YYMMDD_HHMM`).
- **Quy ước đặt tên file Log & Report:**
  ```text
  [TaskID]_[YYMMDD]_[HHMM]_[loại].md
  ```
  - Nhật ký công việc: lưu tại `docs/dev-logs/` theo mẫu `docs/dev-logs/TEMPLATE-daily-log.md`.
  - Báo cáo thực thi/thực nghiệm: lưu tại `docs/reports/` theo mẫu `docs/reports/TEMPLATE-execution-report.md`.

---

## 4. Nguyên tắc Phát triển Mã nguồn Định lượng (Quant Guardrails)
1. **Zero Look-Ahead Bias:** Mọi phép tính đặc trưng (chuẩn hóa Z-score, ma trận hiệp phương sai, tâm cụm, tỷ trọng Markowitz) trong backtest cuốn chiếu phải chỉ sử dụng dữ liệu trong cửa sổ quá khứ $[t - W, t)$.
2. **Tách biệt Cấu hình & Mã nguồn:** Không hardcode danh sách mã cổ phiếu, cửa sổ thời gian hay tham số tối ưu trong `src/vcm25/`; đọc từ `configs/*.yaml`.
3. **Kiểm chứng Trước & Sau Tái cấu trúc:** Mọi thay đổi trong `src/vcm25/` phải vượt qua `pytest` và đối chiếu khớp số liệu baseline trên kịch bản **F5 ($k=4$, 29 mã)** và **Rolling Backtest (500d/20d)**.

