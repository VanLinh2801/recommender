# Quick Start: Deploy lên Streamlit Cloud

## Tóm tắt

Hệ thống hỗ trợ 2 cách deploy:
1. **Qdrant Cloud** (Khuyến nghị) - Tốt nhất cho production
2. **FAISS** (File-based) - Đơn giản, không cần external service

## Cách 1: Qdrant Cloud (5 phút)

### Bước 1: Tạo Qdrant Cloud cluster

1. Vào https://cloud.qdrant.io/
2. Đăng ký (free)
3. Tạo cluster mới
4. Copy URL và API key

### Bước 2: Upload embeddings

```bash
# Set environment variables
export QDRANT_URL="https://your-cluster.qdrant.io"
export QDRANT_API_KEY="your-api-key"

# Upload
python scripts/upload_to_qdrant_cloud.py
```

### Bước 3: Cấu hình Streamlit Cloud

1. Vào Streamlit Cloud > App > Settings > Secrets
2. Thêm:
```
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-api-key
```

### Bước 4: Deploy

Push code lên GitHub và deploy trên Streamlit Cloud. Xong!

## Cách 2: FAISS (2 phút)

### Bước 1: Cập nhật requirements

File `requirements_streamlit.txt` đã có `faiss-cpu`.

### Bước 2: Đảm bảo embeddings file trong repo

File `recommend/embedding/book_embeddings.parquet` phải được commit vào GitHub.

### Bước 3: Deploy

Push code và deploy. Code sẽ tự động dùng FAISS nếu không có Qdrant.

## Code tự động chọn

Code đã tự động chọn phương thức:

```python
from recommend.vector_search import get_vector_search

# Tự động: Qdrant Cloud nếu có env vars, FAISS nếu không
search = get_vector_search()
results = search.search("sách khoa học", top_k=10)
```

## Kiểm tra

Sau khi deploy, kiểm tra logs trong Streamlit Cloud:
- Nếu thấy "Using Qdrant for vector search" → Đang dùng Qdrant Cloud
- Nếu thấy "FAISS index created" → Đang dùng FAISS

## Troubleshooting

**Lỗi: Qdrant connection failed**
→ Kiểm tra QDRANT_URL và QDRANT_API_KEY trong secrets

**Lỗi: FAISS not found**
→ Thêm `faiss-cpu` vào requirements và redeploy

**Lỗi: Embeddings file not found**
→ Đảm bảo file được commit vào GitHub repo

