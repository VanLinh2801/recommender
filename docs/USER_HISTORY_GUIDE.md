# Hướng dẫn Hệ thống Học từ Lịch sử Người dùng

## Tổng quan

Hệ thống này cho phép ứng dụng Book Recommender học từ lịch sử tương tác của người dùng để cải thiện chất lượng đề xuất. Hệ thống tự động theo dõi các hành vi của người dùng và sử dụng dữ liệu này để đưa ra đề xuất cá nhân hóa.

## Các thành phần chính

### 1. UserHistory Module (`recommend/user_history.py`)

Module này quản lý việc lưu trữ và phân tích lịch sử tương tác của người dùng.

**Tính năng:**
- Lưu trữ các tương tác: view, click, favorite, cart_add, cart_remove, purchase
- Phân tích preferences của người dùng (categories, authors yêu thích)
- Tìm người dùng tương tự (collaborative filtering)
- Lưu trữ ratings
- Thống kê về sách

**Database:**
- SQLite database tại `data/user_history.db`
- 3 bảng chính:
  - `interactions`: Lưu tất cả tương tác
  - `user_profiles`: Lưu profile người dùng
  - `ratings`: Lưu đánh giá của người dùng

### 2. BookRecommender (`recommend/recommender.py`)

Recommender engine sử dụng lịch sử người dùng để đưa ra đề xuất.

**Các chiến lược đề xuất:**
1. **Content-based filtering**: Dựa trên categories và authors yêu thích
2. **Collaborative filtering**: Dựa trên sách của người dùng tương tự
3. **Popular books**: Sách phổ biến (fallback)

### 3. Utils (`utils.py`)

Các hàm tiện ích cho Streamlit:
- `get_or_create_user_id()`: Tạo/lấy user_id cho session
- `track_interaction()`: Ghi lại tương tác
- `get_user_history()`: Lấy instance UserHistory

## Cách hoạt động

### 1. Tracking Interactions (Tự động)

Hệ thống tự động theo dõi các tương tác sau:

- **view**: Khi người dùng xem một cuốn sách
- **click**: Khi người dùng click vào sách để xem chi tiết
- **favorite**: Khi người dùng thêm vào yêu thích
- **cart_add**: Khi người dùng thêm vào giỏ hàng
- **cart_remove**: Khi người dùng xóa khỏi giỏ hàng
- **purchase**: Khi người dùng mua sách (có thể thêm sau)

### 2. Learning Process

Hệ thống học từ lịch sử theo các bước:

1. **Thu thập dữ liệu**: Mỗi tương tác được ghi lại với timestamp
2. **Phân tích preferences**: 
   - Đếm tần suất tương tác với categories/authors
   - Gán trọng số: purchase (5), favorite (3), cart_add (2), view/click (1)
3. **Tạo đề xuất**:
   - Ưu tiên sách từ categories/authors yêu thích
   - Loại trừ sách đã xem/favorite/cart
   - Kết hợp với collaborative filtering

### 3. User ID Management

- Mỗi session Streamlit có một `user_id` duy nhất
- Lưu trong `st.session_state.user_id`
- Format: `user_{8_chars_hex}`

## Sử dụng trong Code

### Tracking một tương tác

```python
from utils import track_interaction

# Track khi user click vào sách
track_interaction(book_id, "click", {"page": "home"})

# Track khi thêm vào yêu thích
track_interaction(book_id, "favorite", {"page": "detail"})
```

### Lấy recommendations

```python
from utils import get_or_create_user_id, get_user_history
from recommend.recommender import BookRecommender

user_id = get_or_create_user_id()
user_history = get_user_history()
recommender = BookRecommender(user_history=user_history)

# Lấy recommendations
recommendations = recommender.get_recommendations(user_id, limit=10, books_df=df)
```

### Phân tích preferences

```python
from recommend.user_history import UserHistory

user_history = UserHistory()
preferences = user_history.get_user_preferences(user_id, books_df=df)

print(preferences['favorite_categories'])
print(preferences['favorite_authors'])
```

## Cải thiện đề xuất

### 1. Tăng trọng số cho tương tác quan trọng

Trong `recommend/recommender.py`, có thể điều chỉnh trọng số:

```python
weights = {
    'purchase': 5,    # Cao nhất
    'favorite': 3,
    'cart_add': 2,
    'view': 1,
    'click': 1
}
```

### 2. Điều chỉnh số lượng similar users

```python
similar_users = self.user_history.get_similar_users(
    user_id, 
    min_common_books=2  # Tăng để tìm users tương tự hơn
)
```

### 3. Thêm features mới

- Time-based recommendations (sách mới, trending)
- Price-based filtering
- Rating-based boosting
- Seasonal recommendations

## Database Schema

### interactions
```
- id: INTEGER PRIMARY KEY
- user_id: TEXT
- book_id: TEXT
- interaction_type: TEXT (view, click, favorite, etc.)
- timestamp: DATETIME
- metadata: TEXT (JSON)
```

### user_profiles
```
- user_id: TEXT PRIMARY KEY
- favorite_categories: TEXT (JSON)
- favorite_authors: TEXT (JSON)
- preferred_price_range: TEXT
- last_updated: DATETIME
```

### ratings
```
- id: INTEGER PRIMARY KEY
- user_id: TEXT
- book_id: TEXT
- rating: INTEGER (1-5)
- timestamp: DATETIME
```

## Best Practices

1. **Không track quá nhiều**: Tránh track mỗi lần scroll hoặc hover
2. **Track các hành động có ý nghĩa**: click, favorite, cart_add
3. **Sử dụng metadata**: Lưu thông tin bổ sung (page, source, etc.)
4. **Privacy**: Có thể thêm xóa lịch sử sau một thời gian
5. **Performance**: Database được index để query nhanh

## Troubleshooting

### Database không tạo được
- Kiểm tra quyền ghi trong thư mục `data/`
- Đảm bảo thư mục `data/` tồn tại

### Recommendations không thay đổi
- Cần có đủ tương tác (ít nhất 3-5 lần)
- Kiểm tra xem interactions có được lưu không

### Performance chậm
- Database được index, nhưng nếu có nhiều dữ liệu, có thể cần optimize
- Có thể cache recommendations trong Redis

## Tương lai

- [ ] Real-time learning (cập nhật recommendations ngay lập tức)
- [ ] A/B testing cho các chiến lược đề xuất
- [ ] Deep learning models (neural collaborative filtering)
- [ ] Multi-armed bandit cho exploration/exploitation
- [ ] Explainable recommendations (giải thích tại sao đề xuất)

