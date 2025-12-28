# Sửa lỗi ID Mismatch trong Qdrant

## Vấn đề

Trước đây, hệ thống sử dụng `book_id` trực tiếp làm point ID trong Qdrant. Điều này gây ra vấn đề:

1. **ID không liên tục**: Book_id trong parquet file không liên tục (1, 2, 3, 4, 5, 6, 7, 10, 12, 13...)
2. **Mismatch khi hiển thị**: Khi search trả về point ID, có thể không khớp với book_id thực tế trong database
3. **Khó quản lý**: Nếu có dữ liệu cũ trong Qdrant với ID khác, sẽ gây conflict

## Giải pháp

### Thay đổi cách lưu trữ

**Trước:**
- Point ID = `book_id` (1, 2, 3, 10, 12...)
- Payload chỉ lưu `book_id` để backup

**Sau:**
- Point ID = `index` (0, 1, 2, 3, 4... - liên tục từ 0)
- Payload lưu `book_id` thực tế

### Thay đổi cách tìm kiếm

**Trước:**
```python
# Lấy book_id trực tiếp từ point ID
'book_id': result.id
```

**Sau:**
```python
# Lấy book_id từ payload (đảm bảo đúng)
book_id = result.payload.get('book_id') if result.payload else result.id
'book_id': book_id
```

### Thay đổi search_by_book_id

**Trước:**
```python
# Tìm trực tiếp bằng point ID
points = self.qdrant.retrieve(ids=[book_id])
```

**Sau:**
```python
# Tìm bằng book_id trong payload
scroll_result = self.qdrant.scroll(
    scroll_filter=Filter(
        must=[FieldCondition(key="book_id", match=MatchValue(value=book_id))]
    ),
    limit=1,
    with_vectors=True
)
```

## Files đã sửa

1. **`recommend/qdrant/load_embeddings.py`**
   - Sử dụng `idx` (index) làm point ID thay vì `book_id`
   - Lưu `book_id` thực tế trong payload

2. **`recommend/qdrant/load_image_embeddings.py`**
   - Tương tự như trên cho image embeddings

3. **`recommend/qdrant/search.py`**
   - Lấy `book_id` từ payload thay vì từ point ID
   - Sửa `search_by_book_id` để tìm bằng Filter

4. **`recommend/qdrant/search_images.py`**
   - Tương tự như search.py cho image search

## Cách reload embeddings

Nếu bạn đã có dữ liệu cũ trong Qdrant, cần reload lại:

### Text Embeddings

```bash
cd recommend/qdrant
python load_embeddings.py --recreate
```

Hoặc trong Python:
```python
from recommend.qdrant.load_embeddings import load_and_upsert_embeddings

load_and_upsert_embeddings(recreate_collection=True)
```

### Image Embeddings

```bash
cd recommend/qdrant
python load_image_embeddings.py --recreate
```

Hoặc trong Python:
```python
from recommend.qdrant.load_image_embeddings import load_and_upsert_image_embeddings

load_and_upsert_image_embeddings(recreate_collection=True)
```

## Lợi ích

1. ✅ **ID liên tục**: Point ID bắt đầu từ 0, liên tục, dễ quản lý
2. ✅ **Không mismatch**: Book_id luôn lấy từ payload, đảm bảo đúng
3. ✅ **Tương thích ngược**: Code vẫn hoạt động với dữ liệu cũ (fallback về result.id)
4. ✅ **Dễ debug**: Có thể kiểm tra payload để xem book_id thực tế

## Lưu ý

- **Backup trước khi reload**: Nếu có dữ liệu quan trọng, nên backup trước
- **Thời gian reload**: Tùy vào số lượng embeddings, có thể mất vài phút
- **Kiểm tra sau reload**: Nên test search để đảm bảo hoạt động đúng

## Kiểm tra

Sau khi reload, kiểm tra:

```python
from recommend.qdrant.search import BookSearch

searcher = BookSearch()
results = searcher.search("sách khoa học", top_k=5)

for result in results:
    print(f"Book ID: {result['book_id']}, Score: {result['score']}")
    # Book ID phải khớp với ID trong database
```

## Tương lai

Có thể cải thiện thêm:
- [ ] Tạo index trên payload.book_id để tìm nhanh hơn
- [ ] Cache mapping book_id -> point_id để tăng tốc
- [ ] Validation khi load để đảm bảo book_id tồn tại trong database

