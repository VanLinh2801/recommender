# Recommendation System Module

Thư mục này chứa các module và script liên quan đến hệ thống recommendation và embedding.

## Cấu trúc

```
recommend/
├── __init__.py                    # Package initialization
├── models.py                      # Pydantic models cho recommendation
├── recommender.py                 # Main recommendation engine
├── generate_embedding_text.py     # Tạo embedding_text từ books_clean.parquet
├── eda_embedding_data.py          # EDA và visualization cho embedding data
├── train_vietnamese_embedding_bge_m3.py  # Fine-tune BGE-M3 model cho tiếng Việt
└── visualize/                     # Kết quả visualization từ EDA
    ├── word_frequency.png
    ├── wordcloud.png
    ├── category_distribution.png
    └── ...
```

## Các file chính

### `recommender.py`
Main recommendation engine sử dụng Qdrant và Redis để:
- Semantic search dựa trên embedding
- Collaborative filtering
- Hybrid recommendation

### `models.py`
Pydantic models cho recommendation API:
- `RecommendationRequest`
- `RecommendationResponse`
- `Book`, `User` models

### `generate_embedding_text.py`
Script để tạo `embedding_text` từ dữ liệu sách:
- Input: `data/processed/books_clean.parquet`
- Output: `data/processed/books_embedding_text.jsonl`
- Xử lý và làm sạch title, description, category
- Tạo văn bản tiếng Việt mạch lạc cho embedding

### `eda_embedding_data.py`
Exploratory Data Analysis cho embedding data:
- Phân tích thống kê text (length, word frequency, etc.)
- Visualization (wordcloud, distribution, correlation)
- Output: `visualize/` folder

### `train_vietnamese_embedding_bge_m3.py`
Script để fine-tune BAAI/bge-m3 model:
- Chạy trên Google Colab Pro với GPU A100
- Fine-tune cho dữ liệu sách tiếng Việt
- Sử dụng Multiple Negatives Ranking Loss
- Output: Model được lưu vào Google Drive

## Workflow

1. **Chuẩn bị dữ liệu**: Chạy `generate_embedding_text.py` để tạo embedding text
2. **Phân tích dữ liệu**: Chạy `eda_embedding_data.py` để EDA và visualization
3. **Train model** (tùy chọn): Chạy `train_vietnamese_embedding_bge_m3.py` trên Colab để fine-tune
4. **Sử dụng**: Import `BookRecommender` từ `recommender.py` trong backend

## Dependencies

- `sentence-transformers`: Cho embedding models
- `qdrant-client`: Vector database
- `redis`: Caching
- `polars`: Data processing
- `pandas`, `numpy`: Data analysis
- `matplotlib`, `seaborn`, `wordcloud`: Visualization

## Notes

- Tất cả các script sử dụng `BASE_DIR.parent` để truy cập `data/` folder ở project root
- Visualization outputs được lưu trong `recommend/visualize/`
- Training script được thiết kế để chạy trên Google Colab với GPU

