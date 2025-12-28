# Book Recommender - Streamlit App

Ứng dụng Streamlit multi-page để hiển thị, tìm kiếm và đề xuất sách từ dữ liệu parquet.

## Cài đặt

```bash
pip install -r requirements_streamlit.txt
```

## Chạy ứng dụng

### Windows
```bash
run_streamlit.bat
```

### Linux/Mac hoặc chạy trực tiếp
```bash
streamlit run streamlit_app.py
```

Ứng dụng sẽ tự động mở tại `http://localhost:8501`

## Cấu trúc Ứng dụng

### 🏠 Trang Chủ
- Hiển thị sản phẩm được đề xuất
- Sách từ các thể loại phổ biến
- Thống kê tổng quan

### 📖 Chi Tiết Sản Phẩm
- Thông tin chi tiết về sách
- Ảnh bìa, mô tả, thông tin tác giả
- Sản phẩm liên quan (cùng thể loại/tác giả)
- Nút thêm vào giỏ hàng và yêu thích

### 📂 Danh Mục
- Duyệt sách theo danh mục
- Lọc và tìm kiếm
- Phân trang tự động
- Thống kê theo danh mục

### 📊 Dashboard
- Thống kê dữ liệu tổng quan
- Biểu đồ phân bố thể loại, tác giả, giá
- Metrics của model (Precision, Recall, NDCG)
- So sánh performance các model
- Chất lượng dữ liệu

## Tính năng

- 📚 Multi-page navigation
- 🔍 Tìm kiếm và lọc sách
- 🎯 Đề xuất sản phẩm liên quan
- 📊 Dashboard với biểu đồ tương tác (Plotly)
- 📈 Model metrics và so sánh
- 💾 Cache dữ liệu để tăng tốc độ

## Yêu cầu

- File dữ liệu: `data/processed/books_clean.parquet`
- Python 3.8+
- Streamlit, Pandas, Polars, Plotly

## Cấu trúc File

```
Book Recommender/
├── streamlit_app.py          # File chính - Navigation
├── pages/                    # Các trang con
│   ├── 1_🏠_Trang_Chủ.py
│   ├── 2_📖_Chi_Tiết_Sản_Phẩm.py
│   ├── 3_📂_Danh_Mục.py
│   └── 4_📊_Dashboard.py
├── requirements_streamlit.txt
└── data/processed/
    └── books_clean.parquet
```

## Lưu ý

- Ứng dụng chỉ đọc dữ liệu từ file parquet, không cần database
- Dữ liệu được cache để tăng tốc độ tải
- Tự động phát hiện các cột có sẵn trong dữ liệu
- Model metrics hiện tại là placeholder, có thể thay thế bằng metrics thực tế
