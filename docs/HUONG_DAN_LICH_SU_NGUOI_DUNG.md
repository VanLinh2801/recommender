# Hướng dẫn: Học từ Lịch sử Người dùng

## Tổng quan

Hệ thống Book Recommender đã được nâng cấp để **học từ lịch sử tương tác của người dùng** và đưa ra đề xuất cá nhân hóa. Hệ thống tự động theo dõi hành vi của người dùng và sử dụng dữ liệu này để cải thiện chất lượng đề xuất.

## Các tính năng đã thêm

### 1. ✅ Theo dõi Tương tác Tự động

Hệ thống tự động ghi lại các hành động sau:
- **Xem sách** (view): Khi sách được hiển thị trên trang
- **Click** (click): Khi người dùng click để xem chi tiết
- **Yêu thích** (favorite): Khi thêm vào danh sách yêu thích
- **Thêm giỏ hàng** (cart_add): Khi thêm vào giỏ hàng
- **Xóa khỏi giỏ** (cart_remove): Khi xóa khỏi giỏ hàng

### 2. ✅ Phân tích Preferences

Hệ thống tự động phân tích:
- **Categories yêu thích**: Dựa trên tần suất tương tác
- **Authors yêu thích**: Dựa trên sách đã xem/favorite
- **Trọng số tương tác**: 
  - Mua hàng: 5 điểm
  - Yêu thích: 3 điểm
  - Thêm giỏ: 2 điểm
  - Xem/Click: 1 điểm

### 3. ✅ Đề xuất Thông minh

Hệ thống sử dụng 3 chiến lược:
1. **Content-based**: Đề xuất sách từ categories/authors yêu thích
2. **Collaborative filtering**: Đề xuất sách từ người dùng tương tự
3. **Popular books**: Sách phổ biến (khi chưa có đủ dữ liệu)

## Cách sử dụng

### Tự động hoạt động

Hệ thống **tự động hoạt động** - không cần cấu hình thêm:

1. Khi người dùng xem trang chủ → Tự động track "view"
2. Khi click vào sách → Tự động track "click"
3. Khi thêm yêu thích → Tự động track "favorite"
4. Khi thêm giỏ hàng → Tự động track "cart_add"

### Xem lịch sử (Tùy chọn)

Bạn có thể xem lịch sử của mình bằng cách:

```python
from recommend.user_history import UserHistory

user_history = UserHistory()
user_id = "user_12345678"  # ID của bạn

# Xem tất cả tương tác
interactions = user_history.get_user_interactions(user_id)
print(interactions)

# Xem sách yêu thích
favorites = user_history.get_user_favorite_books(user_id)
print(favorites)

# Xem preferences
preferences = user_history.get_user_preferences(user_id, books_df=df)
print(preferences['favorite_categories'])
```

## Cấu trúc Database

Dữ liệu được lưu trong SQLite tại `data/user_history.db`:

- **interactions**: Tất cả tương tác của người dùng
- **user_profiles**: Profile và preferences
- **ratings**: Đánh giá của người dùng (nếu có)

## Cách hệ thống học

### Bước 1: Thu thập dữ liệu
- Mỗi hành động được ghi lại với timestamp
- Lưu metadata (trang nào, nguồn nào)

### Bước 2: Phân tích
- Đếm tần suất tương tác với categories/authors
- Tính điểm dựa trên trọng số
- Xác định preferences

### Bước 3: Đề xuất
- Ưu tiên sách từ categories/authors yêu thích
- Loại trừ sách đã xem/favorite
- Kết hợp với sách từ người dùng tương tự

## Ví dụ hoạt động

### Người dùng mới (chưa có lịch sử)
- Hệ thống đề xuất sách phổ biến hoặc ngẫu nhiên

### Sau 5-10 lần tương tác
- Hệ thống bắt đầu nhận diện preferences
- Đề xuất sách từ categories yêu thích

### Sau 20+ lần tương tác
- Hệ thống có đủ dữ liệu để:
  - Tìm người dùng tương tự
  - Đề xuất chính xác hơn
  - Cá nhân hóa cao

## Tùy chỉnh

### Điều chỉnh trọng số

Trong `recommend/user_history.py`, bạn có thể thay đổi:

```python
weights = {
    'purchase': 5,    # Tăng nếu muốn ưu tiên sách đã mua
    'favorite': 3,    # Tăng nếu muốn ưu tiên sách yêu thích
    'cart_add': 2,
    'view': 1,
    'click': 1
}
```

### Điều chỉnh số lượng đề xuất

Trong `pages/1_🏠_Trang_Chủ.py`:

```python
recommended_books = get_recommended_books(
    st.session_state.books_df, 
    limit=12  # Thay đổi số lượng
)
```

## Lưu ý

1. **Privacy**: Dữ liệu chỉ lưu local, không gửi đi đâu
2. **Performance**: Database được index để query nhanh
3. **Storage**: Database tăng dần theo số lượng tương tác
4. **User ID**: Mỗi session có một ID duy nhất

## Troubleshooting

### Recommendations không thay đổi?
- Cần có ít nhất 3-5 lần tương tác
- Kiểm tra xem database có được tạo không (`data/user_history.db`)

### Database không tạo được?
- Kiểm tra quyền ghi trong thư mục `data/`
- Đảm bảo thư mục `data/` tồn tại

### Performance chậm?
- Database được index, nhưng nếu có nhiều dữ liệu (>10k interactions), có thể cần optimize
- Có thể cache recommendations trong Redis (tùy chọn)

## Tương lai

Các tính năng có thể thêm:
- [ ] Real-time learning (cập nhật ngay lập tức)
- [ ] A/B testing
- [ ] Deep learning models
- [ ] Explainable recommendations (giải thích tại sao)
- [ ] Xóa lịch sử tự động sau một thời gian

## Kết luận

Hệ thống giờ đây **học từ lịch sử người dùng** và cải thiện đề xuất theo thời gian. Càng sử dụng nhiều, đề xuất càng chính xác!

