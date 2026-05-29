# 📈 Store Item Demand Forecasting - Differenced LSTM Pipeline

Dự án này tập trung vào bài toán **Dự báo nhu cầu chuỗi thời gian (Time Series Demand Forecasting)**. Cụ thể, hệ thống được thiết kế để dự báo doanh số bán hàng hàng ngày (Sales) cho nhiều sản phẩm (Items) tại nhiều cửa hàng (Stores) khác nhau, sử dụng mạng nén dài - ngắn (LSTM) kết hợp với kỹ thuật sai phân 7 ngày (7-Day Differencing) nhằm triệt tiêu chu kỳ tuần.

---

## 📂 Cấu trúc Thư mục (Directory Structure)

Sau quá trình dọn dẹp và chuẩn hóa, dự án được tổ chức theo cấu trúc sau:

```text
demand-forecasting-kernels-only/
├── data/                  # Thư mục chứa dữ liệu
│   ├── train.csv          # Dữ liệu huấn luyện gốc
│   └── sample_submission.csv
├── notebooks/             # Jupyter Notebooks phục vụ EDA và thử nghiệm
│   ├── Data_Visualization_Analysis.ipynb  # Phân tích dữ liệu EDA, Heatmap, Xu hướng
│   ├── Differenced_LSTM_Pipeline.ipynb    # Pipeline chính sử dụng Differenced LSTM
│   └── Raw_Data_Analysis.ipynb            # Khám phá dữ liệu thô
├── models/                # Lưu trữ trọng số các mô hình đã huấn luyện
│   ├── best_differenced_lstm.pth          # Trọng số của mô hình Differenced LSTM tốt nhất
│   └── best_model_fold_*.pth              # Trọng số từ quá trình Cross-validation (K-Fold)
├── plots/                 # Chứa các biểu đồ kết quả (Output phân tích/Dự báo)
│   ├── Biểu_đồ_nhiệt.png                  # Heatmap phân phối doanh số
│   ├── Tổng_doanh_thu_gốc.png             # Tổng doanh thu theo thời gian
│   └── Final_10_Stores.png, Loss_LSTm.png, ... # Kết quả dự báo và đồ thị Loss
├── docs/                  # Tài liệu tham khảo
│   └── White_Noise_and_Its_Misapplications_Impacts_on_Tim.pdf
└── README.md              # File tài liệu bạn đang đọc
```

---

## 🧠 Phương pháp tiếp cận cốt lõi & Feature Engineering

### 1. Kỹ thuật Sai phân 7 ngày (7-Day Differencing)

Mô hình LSTM thuần túy thường gặp khó khăn trong việc học được các chu kỳ tuần (Weekly Seasonality) và xu hướng tăng dài hạn (Linear Trend) khi dự báo. Dự án này sử dụng giải pháp **Sai phân 7 ngày (7-Day Differencing)**:

Thay vì yêu cầu mô hình dự báo trực tiếp doanh thu $Y_t$, hệ thống huấn luyện mô hình để dự báo **sự chênh lệch doanh thu so với đúng ngày này tuần trước**:
$$ \Delta Y_t = Y_t - Y_{t-7} $$

**Lợi ích kép của phương pháp:**
- **Triệt tiêu Lag 7 (Tính mùa vụ theo tuần):** Dữ liệu được đưa về dạng phẳng hơn, loại bỏ những biến động lặp lại mỗi cuối tuần.
- **Triệt tiêu Linear Trend (Xu hướng tăng trưởng):** Phép trừ sai phân tự động gạch bỏ xu hướng dài hạn mà không cần dùng đến các bộ hồi quy tuyến tính bổ trợ.

> **Quá trình Phục hồi (Inverse Differencing):** 
> Sau khi mô hình dự báo ra $\Delta Y_t$, kết quả doanh thu cuối cùng được khôi phục dễ dàng bằng phép cộng: $\hat{Y}_t = Y_{t-7} + \Delta \hat{Y}_t$

### 2. Trích xuất đặc trưng thời gian (Temporal Feature Engineering)

Bên cạnh phương pháp sai phân, để giúp mô hình LSTM định vị tốt hơn bối cảnh ngày tháng, các kỹ thuật biến đổi đặc trưng đã được áp dụng:

- **Mã hóa chu kỳ tuần bằng vòng tròn lượng giác (Sin/Cos Encoding):** 
  Thay vì dùng một con số tuyến tính (như 0 cho Thứ 2, 6 cho Chủ Nhật) gây ra sự đứt gãy ảo giữa Chủ Nhật và Thứ Hai (6 cách xa 0), hệ thống đã chuyển đổi `day_of_week` thành tọa độ trên vòng tròn thông qua cặp hàm `sin` và `cos`. Kỹ thuật Cyclical Encoding này giúp mô hình nhận diện chính xác tính liên tục và quay vòng lặp đi lặp lại của thời gian.

- **Biến chỉ báo Cuối tuần (Weekend Indicator Flag):** 
  Hành vi tiêu dùng và tổng doanh thu thường có xu hướng thay đổi đột ngột (tăng mạnh) vào các ngày nghỉ. Một cờ nhị phân (0 hoặc 1) được tạo riêng để đánh dấu Thứ 7 và Chủ Nhật, đóng vai trò như một tín hiệu mạnh (strong signal trigger) giúp LSTM dễ dàng nhận biết và điều chỉnh trọng số dự báo ngay lập tức cho nhóm ngày đặc thù này.

---

## 🚀 Hướng dẫn sử dụng

### 1. Phân tích Dữ liệu (EDA)
- Để có cái nhìn tổng quan về bộ dữ liệu, phân phối doanh số, tính chu kỳ và xu hướng, hãy mở và chạy file:  
  `notebooks/Data_Visualization_Analysis.ipynb`

### 2. Huấn luyện Mô hình LSTM
- Để xem hoặc chạy lại quá trình huấn luyện End-to-End với kiến trúc Differenced LSTM, hãy mở:  
  `notebooks/Differenced_LSTM_Pipeline.ipynb`
- Notebook này chứa toàn bộ pipeline từ:
  - Khai phá và Tiền xử lý (Differencing, Scaling)
  - Khởi tạo PyTorch DataLoader
  - Kiến trúc Pytorch LSTM Model
  - Huấn luyện với cơ chế K-Fold Cross Validation và Early Stopping
  - Đánh giá (Evaluation) và Inverse Transform.

### 3. Triển khai nhanh (Dạng Script)
- Nếu bạn muốn chạy trên Terminal hoặc Server (không dùng Jupyter), sử dụng script Python:  
  `python scripts/Differenced_LSTM_Pipeline.py`

### 4. Phân tích thống kê truyền thống bằng R
- Nằm trong thư mục `R_analysis/`, cung cấp góc nhìn từ khía cạnh thống kê truyền thống (ARIMA, SARIMA, Stationarity Tests) làm Baseline so sánh với Deep Learning.

---

## 📊 Kết quả (Evaluation)

Kết quả chi tiết được trực quan hóa và lưu sẵn trong thư mục `plots/`. Bạn có thể tham khảo:
- Đồ thị quá trình hội tụ (Loss curve): `plots/Loss_LSTm.png`
- Đồ thị dự báo cho 10 cửa hàng: `plots/Final_10_Stores.png`
- Biểu đồ phân phối sai số thặng dư (Residuals): `plots/Final_Res.png`

**Lưu ý:** Tất cả các đồ thị trên được trích xuất trực tiếp từ đầu ra của các cell trong Jupyter Notebooks nhằm mục đích đưa vào báo cáo tiện lợi hơn.

---
*Dự án được sắp xếp và quản lý gọn gàng để dễ dàng mở rộng và thử nghiệm với các phương pháp nén chuỗi thời gian tiên tiến hơn (Transformer, Temporal Convolutional Networks).*
