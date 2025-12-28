# Hướng dẫn Deploy lên Streamlit Cloud

## Vấn đề

Streamlit Cloud không có Qdrant server sẵn, nhưng hệ thống cần vector search để thực hiện content-based recommendations.

## Giải pháp

Có 2 cách:

### 1. Sử dụng Qdrant Cloud (Khuyến nghị)

Qdrant Cloud cung cấp free tier với 1GB storage - đủ cho hầu hết use cases.

#### Bước 1: Tạo Qdrant Cloud account

1. Truy cập https://cloud.qdrant.io/
2. Đăng ký tài khoản (free)
3. Tạo cluster mới
4. Lấy URL và API key

#### Bước 2: Upload embeddings lên Qdrant Cloud

```python
from qdrant_client import QdrantClient
from recommend.qdrant.load_embeddings import load_and_upsert_embeddings

# Kết nối Qdrant Cloud
client = QdrantClient(
    url="https://your-cluster.qdrant.io",
    api_key="your-api-key"
)

# Upload embeddings
load_and_upsert_embeddings(
    qdrant_host="your-cluster.qdrant.io",
    qdrant_port=443,  # HTTPS
    recreate_collection=True
)
```

Hoặc sử dụng script:

```bash
# Set environment variables
export QDRANT_URL="https://your-cluster.qdrant.io"
export QDRANT_API_KEY="your-api-key"

# Run upload script
python recommend/qdrant/load_embeddings.py --recreate
```

#### Bước 3: Cấu hình Streamlit Cloud

1. Vào Streamlit Cloud dashboard
2. Chọn app của bạn
3. Vào "Settings" > "Secrets"
4. Thêm secrets:

```
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your-api-key
```

#### Bước 4: Cập nhật code

Code đã tự động hỗ trợ Qdrant Cloud qua environment variables:

```python
from recommend.vector_search import get_vector_search

# Tự động detect Qdrant Cloud từ env vars
search = get_vector_search()
results = search.search("sách khoa học", top_k=10)
```

### 2. Sử dụng FAISS (File-based) - Fallback

Nếu không muốn dùng Qdrant Cloud, có thể dùng FAISS với file embeddings.

#### Bước 1: Cài đặt FAISS

Thêm vào `requirements_streamlit.txt`:

```
faiss-cpu
```

#### Bước 2: Upload embeddings file

1. Upload file `recommend/embedding/book_embeddings.parquet` lên GitHub repo
2. Đảm bảo file được commit vào repo

#### Bước 3: Sử dụng trong code

```python
from recommend.vector_search import get_vector_search

# Force sử dụng FAISS
search = get_vector_search(use_qdrant=False)
results = search.search("sách khoa học", top_k=10)
```

## Cấu trúc Code

Code đã được thiết kế để tự động chọn phương thức:

1. **Nếu có QDRANT_URL và QDRANT_API_KEY**: Dùng Qdrant Cloud
2. **Nếu có QDRANT_HOST và QDRANT_PORT**: Dùng Qdrant local
3. **Nếu không có Qdrant**: Tự động fallback về FAISS

## Ví dụ sử dụng

### Trong Streamlit app

```python
import streamlit as st
from recommend.vector_search import get_vector_search

@st.cache_resource
def get_search():
    return get_vector_search()

search = get_search()

# Search
query = st.text_input("Tìm kiếm sách...")
if query:
    results = search.search(query, top_k=10)
    for result in results:
        st.write(f"Book ID: {result['book_id']}, Score: {result['score']}")
```

### Trong Recommender

```python
from recommend.recommender import BookRecommender
from recommend.vector_search import get_vector_search
from recommend.user_history import UserHistory

# Vector search tự động chọn Qdrant hoặc FAISS
vector_search = get_vector_search()

# Recommender vẫn hoạt động bình thường
recommender = BookRecommender(
    user_history=UserHistory()
)

# Recommendations sẽ sử dụng vector search nếu cần
recommendations = recommender.get_recommendations(user_id, limit=10, books_df=df)
```

## So sánh

| Tính năng | Qdrant Cloud | FAISS |
|-----------|--------------|-------|
| Setup | Cần tạo account | Chỉ cần file |
| Performance | Rất nhanh | Nhanh |
| Scalability | Tốt | Giới hạn bởi RAM |
| Cost | Free tier 1GB | Miễn phí |
| Real-time updates | Có | Không (cần reload file) |

## Troubleshooting

### Lỗi: Qdrant connection failed

- Kiểm tra QDRANT_URL và QDRANT_API_KEY trong Streamlit secrets
- Đảm bảo cluster đã được tạo và active
- Kiểm tra firewall/network

### Lỗi: FAISS not found

- Thêm `faiss-cpu` vào requirements
- Redeploy app

### Lỗi: Embeddings file not found

- Đảm bảo file `recommend/embedding/book_embeddings.parquet` được commit vào repo
- Kiểm tra đường dẫn file

## Best Practices

1. **Sử dụng Qdrant Cloud cho production**: Tốt hơn về performance và scalability
2. **Sử dụng FAISS cho development**: Dễ setup, không cần external service
3. **Cache search results**: Sử dụng `@st.cache_data` để cache kết quả
4. **Monitor usage**: Theo dõi Qdrant Cloud usage để tránh vượt free tier

## Tài liệu tham khảo

- Qdrant Cloud: https://cloud.qdrant.io/
- FAISS: https://github.com/facebookresearch/faiss
- Streamlit Secrets: https://docs.streamlit.io/streamlit-community-cloud/deploy-your-app/secrets-management

