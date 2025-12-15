# QUY TRÌNH NGHIÊN CỨU  
(ĐÂY CHỈ LÀ QUY TRÌNH TẠM THỜI ĐƯỢC TẠO BỞI BẠN O PE NAI-SẼ BỊ THAY ĐỔI TRONG KHI NGHIÊN CỨU)
## Tối ưu hóa danh mục đầu tư bằng thuật toán phân cụm và Markowitz  
**Dữ liệu cổ phiếu VN30 giai đoạn 2020–2025**

Tài liệu này mô tả **quy trình nghiên cứu chi tiết** nhằm trả lời đầy đủ các câu hỏi nghiên cứu xoay quanh việc kết hợp **thuật toán phân cụm (Clustering)** và **mô hình Markowitz** trong quản trị danh mục đầu tư tại thị trường chứng khoán Việt Nam.

---

## 1. Tổng quan quy trình nghiên cứu

Quy trình nghiên cứu tổng thể được xây dựng theo các bước sau:

B1. Chuẩn bị dữ liệu & tiền xử lý

B2. Xây dựng tập đặc trưng cho phân cụm

B3. Thực hiện phân cụm (nhiều thuật toán – nhiều tiêu chí)

B4. Đánh giá & lựa chọn cấu hình phân cụm tối ưu

B5. Xây dựng danh mục đầu tư theo Markowitz

B6. So sánh hiệu quả các chiến lược danh mục

B7. Phân tích theo thời gian & mức độ ổn định

B8. Kiểm tra overfitting & khả năng ứng dụng thực tiễn


Mỗi bước trong quy trình sẽ tạo ra các kết quả trung gian giúp trả lời trực tiếp một hoặc nhiều câu hỏi nghiên cứu.

---

## 2. Bước 1 – Chuẩn bị dữ liệu và tiền xử lý

### 2.1. Dữ liệu cần chuẩn bị
- Giá đóng cửa điều chỉnh (Adjusted Close) của các cổ phiếu thuộc VN30
- Giai đoạn: 01/2020 – 12/2025
- Tần suất: dữ liệu ngày (daily)
- Thông tin ngành của từng cổ phiếu (dùng cho phân tích hậu nghiệm)

### 2.2. Tiền xử lý dữ liệu
- Tính lợi suất: simple return hoặc log return
- Xử lý dữ liệu thiếu (missing values)
- Chuẩn hóa dữ liệu (StandardScaler hoặc MinMaxScaler)

### 2.3. Kết quả đầu ra
- Ma trận lợi suất (Return matrix)
- Ma trận phương sai – hiệp phương sai (Covariance matrix)
- Ma trận tương quan (Correlation matrix)

**Mục đích nghiên cứu**
- Đánh giá mức độ tương quan cao giữa các cổ phiếu VN30
- Làm cơ sở để kiểm chứng sự cần thiết của phân cụm

---

## 3. Bước 2 – Xây dựng tiêu chí phân cụm (Feature Engineering)

Thay vì phân cụm trực tiếp trên giá cổ phiếu, nghiên cứu sử dụng **đặc trưng hành vi giá**.

### 3.1. Các bộ đặc trưng đề xuất

| Ký hiệu | Tiêu chí phân cụm |
|------|------------------|
| F1 | Lợi suất trung bình (Mean Return), Độ biến động (Volatility) |
| F2 | Độ biến động (Volatility), Beta |
| F3 | Khoảng cách dựa trên tương quan (Correlation-based distance) |
| F4 | Chỉ báo kỹ thuật (MA, RSI, Bollinger Bands, ATR, ...) |
| F5 | Kết hợp (Return + Volatility + Correlation) |

### 3.2. Kết quả đầu ra
- Nhiều tập dữ liệu đặc trưng phục vụ so sánh

**Mục đích nghiên cứu**
- Xác định tiêu chí phân cụm nào tạo ra các cụm có ý nghĩa đầu tư cao nhất

---

## 4. Bước 3 – Thực hiện phân cụm (Data Mining Core)

### 4.1. Các thuật toán phân cụm sử dụng
- K-Means (số cụm k từ 2 đến 8)
- Hierarchical Clustering (Ward linkage)
- DBSCAN (tối ưu tham số eps và min_samples)

### 4.2. Đánh giá chất lượng phân cụm
- Silhouette Score
- Davies–Bouldin Index
- Trực quan hóa bằng PCA, dendrogram

### 4.3. Kết quả đầu ra
- Nhãn cụm cho từng cổ phiếu tương ứng với mỗi cấu hình

**Mục đích nghiên cứu**
- So sánh các thuật toán phân cụm
- Xác định số lượng cụm tối ưu

---

## 5. Bước 4 – Đánh giá ý nghĩa đầu tư của các cụm

### 5.1. Phân tích tương quan
- Tương quan trung bình trong cụm (Intra-cluster correlation)
- Tương quan trung bình giữa các cụm (Inter-cluster correlation)

### 5.2. Phân tích ngành
- Tỷ lệ cổ phiếu cùng ngành trong mỗi cụm

**Mục đích nghiên cứu**
- Đánh giá khả năng giảm rủi ro do tương quan cao
- Xác định cụm phản ánh ngành hay hành vi giá

---

## 6. Bước 5 – Xây dựng danh mục đầu tư theo Markowitz

### 6.1. Các chiến lược danh mục

| Ký hiệu | Chiến lược |
|------|-----------|
| P1 | Markowitz truyền thống (toàn bộ VN30) |
| P2 | Markowitz trên từng cụm |
| P3 | Chọn 1–2 cổ phiếu đại diện mỗi cụm |
| P4 | Danh mục chọn ngẫu nhiên |
| P5 | Markowitz có ràng buộc tỷ trọng theo cụm |

### 6.2. Ràng buộc
- Không bán khống
- Giới hạn tỷ trọng tối đa mỗi cổ phiếu
- Giới hạn số cổ phiếu mỗi cụm

### 6.3. Kết quả đầu ra
- Lợi suất kỳ vọng, độ biến động, Sharpe ratio
- Đường biên hiệu quả (Efficient Frontier)

**Mục đích nghiên cứu**
- So sánh hiệu quả giữa Markowitz truyền thống và Markowitz kết hợp phân cụm
- Đánh giá ảnh hưởng của ràng buộc theo cụm

---

## 7. Bước 6 – Backtesting và so sánh danh mục

### 7.1. Thiết kế backtest
- In-sample: 2020–2022
- Out-of-sample: 2023–2025

### 7.2. Chỉ tiêu đánh giá
- Sharpe Ratio
- Max Drawdown
- Độ ổn định lợi suất (variance, rolling return)

**Mục đích nghiên cứu**
- Kiểm tra mức độ đa dạng hóa
- So sánh với danh mục chọn ngẫu nhiên

---

## 8. Bước 7 – Phân tích theo giai đoạn thị trường

### 8.1. Chia giai đoạn
- Giai đoạn COVID-19 (2020)
- Thị trường giảm mạnh (2022)
- Giai đoạn phục hồi (2023–2025)

### 8.2. Phân tích
- Thay đổi cấu trúc phân cụm
- Hiệu quả danh mục theo từng giai đoạn

**Mục đích nghiên cứu**
- Đánh giá tính ổn định của phân cụm
- Kiểm tra hiệu quả trong điều kiện thị trường biến động

---

## 9. Bước 8 – Kiểm tra overfitting và khả năng ứng dụng

### 9.1. Rolling window analysis
- Huấn luyện 2 năm – kiểm tra 1 năm

### 9.2. Chiến lược tái cân bằng
- Định kỳ theo quý hoặc nửa năm

**Mục đích nghiên cứu**
- Đánh giá khả năng giảm overfitting
- Kiểm tra khả năng ứng dụng vào tái cân bằng danh mục thực tế

---

## 10. Kết luận

Quy trình nghiên cứu này đảm bảo:
- Mỗi câu hỏi nghiên cứu đều được trả lời bằng **phân tích định lượng**
- Kết hợp chặt chẽ giữa **Data Mining** và **Tài chính**
- Phù hợp với yêu cầu bài cuối khóa môn Data Mining
- Dễ triển khai thành báo cáo khoa học gồm: Methodology – Results – Discussion

---
