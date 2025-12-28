# Streamlit Book Recommender Demo

Ứng dụng Streamlit đơn giản để hiển thị và tìm kiếm sách, không cần backend/frontend riêng.

## Cài đặt

```bash
pip install -r requirements_streamlit.txt
```

## Chạy ứng dụng

### Windows
```bash
run_streamlit.bat
```

### Linux/Mac
```bash
streamlit run streamlit_app.py
```

Hoặc chạy trực tiếp:
```bash
streamlit run streamlit_app.py
```

## Tính năng

- 📚 Hiển thị danh sách sách từ file `data/processed/books_clean.parquet`
- 🔍 Tìm kiếm sách theo tên, tác giả, mô tả
- 🎯 Lọc sách theo:
  - Thể loại
  - Tác giả
  - Khoảng giá
- 📊 Thống kê dữ liệu:
  - Top 10 thể loại
  - Top 10 tác giả
- 📖 Hiển thị chi tiết sách:
  - Ảnh bìa
  - Thông tin cơ bản
  - Mô tả chi tiết

## Yêu cầu

- File dữ liệu: `data/processed/books_clean.parquet`
- Python 3.8+
- Streamlit, Pandas, Polars

## Lưu ý

- Ứng dụng này chỉ đọc dữ liệu từ file parquet, không cần database
- Dữ liệu được cache để tăng tốc độ tải
- Hỗ trợ phân trang khi có nhiều kết quả

