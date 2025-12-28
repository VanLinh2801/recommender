# Image Embeddings cho Book Recommender

Hướng dẫn sử dụng image embeddings để tìm kiếm và gợi ý sách dựa trên ảnh bìa.

## Tổng quan

Hệ thống sử dụng **CLIP model** (Contrastive Language-Image Pre-training) để tạo embeddings cho ảnh bìa sách. CLIP cho phép:
- **Image-to-image search**: Tìm sách có ảnh bìa tương tự
- **Text-to-image search**: Tìm sách bằng mô tả text (CLIP có thể so sánh text với image embeddings)
- **Hybrid search**: Kết hợp text và image embeddings

## Cài đặt

### 1. Cài đặt dependencies

```bash
pip install -r requirements_image_embeddings.txt
```

Hoặc cài đặt thủ công:

```bash
# Option 1: Transformers (recommended)
pip install transformers torch torchvision pillow requests

# Option 2: open_clip (alternative)
pip install open-clip-torch timm
```

### 2. Đảm bảo Qdrant đang chạy

```bash
# Nếu dùng Docker
docker run -p 6333:6333 qdrant/qdrant

# Hoặc cài đặt local
# Xem: https://qdrant.tech/documentation/quick-start/
```

## Workflow

### Bước 1: Generate Image Embeddings

Chạy script để tạo embeddings cho tất cả ảnh bìa:

```bash
cd recommend
python generate_image_embeddings.py
```

**Tùy chọn:**
- `--force`: Ghi đè file output nếu đã tồn tại

**Output:**
- File: `recommend/embedding/book_image_embeddings.parquet`
- Cache images: `recommend/embedding/image_cache/`

**Lưu ý:**
- Script sẽ tự động download ảnh từ URL và cache lại
- Xử lý batch để tối ưu hiệu suất
- Bỏ qua sách không có ảnh bìa

### Bước 2: Load Embeddings vào Qdrant

Sau khi generate embeddings, load vào Qdrant:

```bash
cd recommend/qdrant
python load_image_embeddings.py
```

**Tùy chọn:**
- `--recreate`: Xóa và tạo lại collection

**Collection name:** `books_images` (riêng biệt với text embeddings collection `books`)

### Bước 3: Sử dụng Image Search

#### Example 1: Search bằng text query

```python
from recommend.qdrant.search_images import ImageSearch

# Khởi tạo searcher
searcher = ImageSearch()

# Search bằng text
results = searcher.search_by_text("sách về khoa học và công nghệ", top_k=10)

for result in results:
    print(f"Book ID: {result['book_id']}, Score: {result['score']:.4f}")
```

#### Example 2: Search bằng image

```python
from PIL import Image
from recommend.qdrant.search_images import ImageSearch

searcher = ImageSearch()

# Từ file ảnh
image = Image.open("path/to/image.jpg")
results = searcher.search_by_image(image, top_k=10)

# Từ URL
results = searcher.search_by_image("https://example.com/book_cover.jpg", top_k=10)
```

#### Example 3: Tìm sách tương tự dựa trên book_id

```python
from recommend.qdrant.search_images import ImageSearch

searcher = ImageSearch()

# Tìm sách có ảnh bìa tương tự với book_id=123
results = searcher.search_by_book_id(123, top_k=10)
```

## Cấu trúc Files

```
recommend/
├── generate_image_embeddings.py    # Script generate embeddings
├── embedding/
│   ├── book_image_embeddings.parquet  # Output embeddings
│   └── image_cache/                    # Cache ảnh đã download
└── qdrant/
    ├── load_image_embeddings.py    # Load embeddings vào Qdrant
    └── search_images.py            # Search utilities
```

## Model Configuration

**Default model:** `openai/clip-vit-base-patch32`
- Embedding dimension: 512
- Distance metric: COSINE

**Có thể thay đổi model:**
- `ViT-B/32`: Tương tự CLIP base
- `ViT-L/14`: Larger model, tốt hơn nhưng chậm hơn
- `ViT-B/16`: Faster alternative

Sửa trong `generate_image_embeddings.py`:
```python
MODEL_NAME = "ViT-B/32"  # Hoặc model khác
```

## Performance Tips

1. **Batch size**: Tăng `BATCH_SIZE` nếu có GPU mạnh (default: 16)
2. **Caching**: Images được cache tự động, không cần download lại
3. **GPU**: Sử dụng GPU để tăng tốc encoding (tự động detect)
4. **Parallel processing**: Có thể chạy nhiều processes để download images song song

## Troubleshooting

### Lỗi: "transformers not available"
```bash
pip install transformers torch torchvision
```

### Lỗi: "CUDA out of memory"
- Giảm `BATCH_SIZE` trong `generate_image_embeddings.py`
- Hoặc dùng CPU: `DEVICE = "cpu"`

### Lỗi: "Connection timeout" khi download ảnh
- Tăng `TIMEOUT` trong `generate_image_embeddings.py`
- Hoặc retry manual cho các URL lỗi

### Lỗi: "Collection already exists"
- Dùng `--recreate` khi load embeddings
- Hoặc xóa collection thủ công trong Qdrant

## Kết hợp Text và Image Embeddings

Có thể kết hợp text và image embeddings để có kết quả tốt hơn:

```python
from recommend.qdrant.search import BookSearch
from recommend.qdrant.search_images import ImageSearch

text_searcher = BookSearch()
image_searcher = ImageSearch()

# Search bằng text
text_results = text_searcher.search("sách về AI", top_k=10)

# Search bằng image
image_results = image_searcher.search_by_text("sách về AI", top_k=10)

# Kết hợp kết quả (weighted fusion)
# ...
```

## Next Steps

1. **Hybrid search**: Tích hợp text + image search trong một query
2. **Multi-modal recommendations**: Gợi ý dựa trên cả text và image
3. **Visual similarity**: Tìm sách có style/design tương tự
4. **Cover generation**: Sử dụng embeddings để generate ảnh bìa mới

