# Qdrant Cloud Setup

## Thông tin Qdrant Cloud

- **URL**: `https://88d44470-14d0-446e-b3c1-b927dca28dce.us-east4-0.gcp.cloud.qdrant.io`
- **API Key**: Đã được cấu hình trong environment variables

## Đã upload

✅ **2454 embeddings** đã được upload thành công lên Qdrant Cloud
✅ Collection `books` đã được tạo với vector size 1024

## Cấu hình cho Streamlit Cloud

Khi deploy lên Streamlit Cloud, thêm vào **Secrets**:

```
QDRANT_URL=https://88d44470-14d0-446e-b3c1-b927dca28dce.us-east4-0.gcp.cloud.qdrant.io
QDRANT_API_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.5fwjplIQ5KvQOFrxxBwp9A6VpDtwtc8RZymhvZ1vo-E
```

## Sử dụng trong code

Code sẽ tự động sử dụng Qdrant Cloud nếu có environment variables:

```python
from recommend.vector_search import get_vector_search

# Tự động kết nối Qdrant Cloud
search = get_vector_search()
results = search.search("sách khoa học", top_k=10)
```

Hoặc trực tiếp:

```python
from recommend.qdrant.search import BookSearch
from qdrant_client import QdrantClient

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

search = BookSearch(qdrant_client=client)
results = search.search("sách khoa học", top_k=10)
```

## Kiểm tra

Để kiểm tra kết nối:

```python
from qdrant_client import QdrantClient

client = QdrantClient(
    url="https://88d44470-14d0-446e-b3c1-b927dca28dce.us-east4-0.gcp.cloud.qdrant.io",
    api_key="your-api-key"
)

collections = client.get_collections()
print(f"Collections: {len(collections.collections)}")

collection_info = client.get_collection("books")
print(f"Points in 'books': {collection_info.points_count}")
```

## Lưu ý

⚠️ **KHÔNG commit API key lên GitHub!**
- File `.qdrant_config.env` đã được thêm vào `.gitignore`
- Chỉ sử dụng Streamlit Secrets để lưu credentials

## Troubleshooting

**Lỗi: Connection failed**
- Kiểm tra URL và API key
- Đảm bảo cluster đang active trên Qdrant Cloud dashboard

**Lỗi: Collection not found**
- Chạy lại script upload: `python scripts/upload_to_qdrant_cloud.py`

**Lỗi: Authentication failed**
- Kiểm tra API key có đúng không
- Đảm bảo API key chưa hết hạn

