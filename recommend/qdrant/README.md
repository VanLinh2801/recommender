# Qdrant Utilities

Thư mục này chứa các utilities để làm việc với Qdrant vector database cho book embeddings.

## Cấu trúc

```
qdrant/
├── __init__.py              # Package initialization
├── load_embeddings.py       # Load và upsert embeddings vào Qdrant
├── search.py                # Semantic search utilities
├── test_search.py           # Test script cho search functionality
├── embedding/               # Embeddings files
│   ├── book_embeddings.parquet
│   └── book_id_mapping.json
└── README.md                # File này
```

## Cài đặt

Đảm bảo Qdrant đang chạy:

```bash
docker-compose up -d qdrant
```

Hoặc chạy Qdrant standalone:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Sử dụng

### 1. Load embeddings vào Qdrant

```python
from recommend.qdrant.load_embeddings import load_and_upsert_embeddings

# Load và upsert embeddings
load_and_upsert_embeddings()

# Hoặc với custom paths
load_and_upsert_embeddings(
    embeddings_file="path/to/embeddings.parquet",
    mapping_file="path/to/mapping.json",
    recreate_collection=True  # Xóa và tạo lại collection
)
```

Hoặc chạy từ command line:

```bash
cd recommend/qdrant
python load_embeddings.py
python load_embeddings.py --recreate  # Xóa và tạo lại collection
```

### 2. Semantic Search

```python
from recommend.qdrant.search import BookSearch

# Khởi tạo searcher
searcher = BookSearch()

# Search bằng text query
results = searcher.search("sách về khoa học", top_k=10)

# Search tương tự dựa trên book_id
similar_books = searcher.search_by_book_id(book_id=1, top_k=5)

# Batch search
queries = ["sách lập trình", "tiểu thuyết", "sách nấu ăn"]
all_results = searcher.batch_search(queries, top_k=5)

# Search với score threshold
results = searcher.search(
    "sách khoa học",
    top_k=10,
    score_threshold=0.7  # Chỉ lấy kết quả có score >= 0.7
)
```

### 3. Test Search

Chạy test suite:

```bash
cd recommend/qdrant
python test_search.py
```

Test suite sẽ kiểm tra:
- Collection info
- Basic semantic search
- Search by book ID
- Batch search
- Score threshold filtering

## Cấu hình

Có thể cấu hình qua environment variables:

```bash
export QDRANT_HOST=localhost
export QDRANT_PORT=6333
```

Hoặc trong code:

```python
from recommend.qdrant.search import BookSearch

searcher = BookSearch(
    qdrant_client=QdrantClient(host="custom-host", port=6333),
    collection_name="custom_collection"
)
```

## Collection Info

Collection mặc định:
- **Name**: `books`
- **Vector size**: Tự động detect từ embeddings (thường là 1024 cho BGE-M3)
- **Distance metric**: `COSINE`
- **Point ID**: `book_id` (sử dụng book_id làm point ID trong Qdrant)

## Kết quả Search

Mỗi kết quả search trả về:

```python
{
    'book_id': int,      # ID của sách
    'score': float,      # Similarity score (0-1, càng cao càng tương tự)
    'payload': dict      # Payload data (hiện tại chỉ có book_id)
}
```

## Lưu ý

1. **Vector Size**: Đảm bảo vector size trong Qdrant khớp với embeddings. Script sẽ tự động detect và cảnh báo nếu không khớp.

2. **Normalization**: Embeddings đã được normalize (L2 norm = 1) để sử dụng COSINE distance hiệu quả.

3. **Batch Size**: Khi upsert embeddings, mặc định batch size là 100. Có thể điều chỉnh nếu cần.

4. **Model Path**: Nếu sử dụng model đã fine-tune, truyền `model_path` vào `BookSearch`:

```python
searcher = BookSearch(
    model_path="/path/to/fine-tuned/model"
)
```

## Troubleshooting

### Collection không tồn tại
- Chạy `load_embeddings.py` để tạo collection và load embeddings

### Vector size mismatch
- Xóa collection cũ và tạo lại: `python load_embeddings.py --recreate`

### Không kết nối được Qdrant
- Kiểm tra Qdrant đang chạy: `docker ps | grep qdrant`
- Kiểm tra host và port trong environment variables

### Search trả về ít kết quả
- Giảm `score_threshold` hoặc tăng `top_k`
- Kiểm tra embeddings đã được load đúng chưa

