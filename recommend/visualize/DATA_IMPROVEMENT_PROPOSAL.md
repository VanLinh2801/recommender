# Đề Xuất Phương Pháp Chỉnh Sửa Dữ Liệu

Dựa trên phân tích EDA cho Text và Images, đây là các vấn đề và phương pháp chỉnh sửa đề xuất.

## 📊 TÓM TẮT VẤN ĐỀ

### Text Embeddings

#### Vấn đề 1: Text quá ngắn
- **133 sách** có < 50 từ (4.4%)
- **55 sách** có < 200 ký tự (1.8%)
- **100 sách** chỉ có 1 câu (3.3%)
- **Min**: 5 từ, 95 ký tự

**Ảnh hưởng**: Text quá ngắn không đủ thông tin để tạo embedding chất lượng, dễ gây nhiễu trong search.

#### Vấn đề 2: Text quá dài
- **175 sách** có > 500 từ (5.8%)
- **Max**: 589 từ, 3978 ký tự
- **Mean**: 224 từ, **Median**: 189 từ

**Ảnh hưởng**: Text quá dài có thể gây vấn đề với model embedding, tốn tài nguyên, và có thể chứa nhiều thông tin không liên quan.

#### Vấn đề 3: Phân phối không đồng đều
- **Std**: 135.44 từ (cao so với mean 224)
- **Q25**: 122 từ, **Q75**: 301 từ (chênh lệch lớn)

**Ảnh hưởng**: Model có thể bias về các text dài hơn.

### Image Embeddings

#### Vấn đề 1: File extension không hợp lệ
- **3 file .docx** (0.1%) - không phải ảnh
- **1 file .jfif** (0.03%)
- **1 file .gif** (0.03%)
- **14 file .png** (0.46%) - OK nhưng ít

**Ảnh hưởng**: File .docx không thể xử lý như ảnh, sẽ gây lỗi khi generate embeddings.

#### Vấn đề 2: Không có ISBN trong URL
- **0%** URL có ISBN (0/3024)
- Tất cả URL từ `cdn1.fahasa.com`

**Ảnh hưởng**: Không thể extract ISBN từ URL để validate hoặc matching.

---

## 🔧 PHƯƠNG PHÁP CHỈNH SỬA ĐỀ XUẤT

### 1. Filter và Xử Lý Text Quá Ngắn

#### A. Filter trong `generate_embedding_text.py`

**Thêm validation sau khi build embedding_text:**

```python
def validate_embedding_text(embedding_text: str, min_words: int = 30, min_chars: int = 200) -> bool:
    """
    Validate embedding text có đủ thông tin không
    
    Args:
        embedding_text: Text cần validate
        min_words: Số từ tối thiểu (default: 30)
        min_chars: Số ký tự tối thiểu (default: 200)
        
    Returns:
        True nếu hợp lệ, False nếu không
    """
    if not embedding_text:
        return False
    
    word_count = len(embedding_text.split())
    char_count = len(embedding_text)
    
    return word_count >= min_words and char_count >= min_chars
```

**Sử dụng trong `process_books()`:**
```python
# Sau khi build embedding_text
if not validate_embedding_text(embedding_text_normalized):
    logger.warning(f"Bỏ qua sách ID {book_id}: embedding_text quá ngắn")
    skipped_count += 1
    continue
```

#### B. Xử lý text quá ngắn bằng cách bổ sung thông tin

**Nếu text quá ngắn, thử:**
1. Lấy thêm thông tin từ category (nếu có)
2. Thêm thông tin từ tác giả, nhà xuất bản
3. Tạo mô tả generic dựa trên category

```python
def enhance_short_text(clean_title: str, category: str, author: str, 
                      clean_description: str, min_words: int = 30) -> str:
    """
    Bổ sung thông tin cho text quá ngắn
    """
    base_text = build_embedding_text(clean_title, category, clean_description)
    
    if len(base_text.split()) >= min_words:
        return base_text
    
    # Bổ sung thông tin
    parts = [base_text]
    
    if author and pd.notna(author):
        parts.append(f"Tác giả của cuốn sách là {author}.")
    
    if category:
        # Thêm mô tả generic về thể loại
        category_descriptions = {
            'tiểu thuyết': 'đây là một tác phẩm văn học hư cấu',
            'kỹ năng sống': 'sách cung cấp các kỹ năng và kiến thức thực tế',
            # ... thêm các thể loại khác
        }
        if category in category_descriptions:
            parts.append(f"Đây là {category_descriptions[category]}.")
    
    enhanced_text = ' '.join(parts)
    
    # Nếu vẫn quá ngắn, thêm mô tả generic
    if len(enhanced_text.split()) < min_words:
        enhanced_text += " Cuốn sách này cung cấp thông tin và kiến thức hữu ích cho độc giả."
    
    return enhanced_text
```

### 2. Truncate và Xử Lý Text Quá Dài

#### A. Truncate trong `build_embedding_text()`

**Đã có sẵn trong code (dòng 276-283), nhưng cần điều chỉnh:**

```python
# Hiện tại: giữ lại 800 từ đầu
# Đề xuất: giữ lại 400-500 từ (đủ thông tin nhưng không quá dài)

if len(desc_words) > 500:  # Thay vì 800
    clean_description = ' '.join(desc_words[:500])
    # Đảm bảo kết thúc ở câu hoàn chỉnh
    last_period = clean_description.rfind('.')
    if last_period > 250:  # Nếu có dấu chấm ở nửa sau
        clean_description = clean_description[:last_period + 1]
```

#### B. Thêm validation max length

```python
def validate_embedding_text(embedding_text: str, 
                           min_words: int = 30, 
                           min_chars: int = 200,
                           max_words: int = 500,
                           max_chars: int = 3000) -> tuple[bool, str]:
    """
    Validate và truncate nếu cần
    
    Returns:
        (is_valid, processed_text)
    """
    if not embedding_text:
        return False, ""
    
    words = embedding_text.split()
    word_count = len(words)
    char_count = len(embedding_text)
    
    # Quá ngắn
    if word_count < min_words or char_count < min_chars:
        return False, embedding_text
    
    # Quá dài - truncate
    if word_count > max_words:
        words = words[:max_words]
        # Đảm bảo kết thúc ở câu hoàn chỉnh
        text = ' '.join(words)
        last_period = text.rfind('.')
        if last_period > max_words // 2:
            text = text[:last_period + 1]
        return True, text
    
    if char_count > max_chars:
        text = embedding_text[:max_chars]
        last_period = text.rfind('.')
        if last_period > max_chars // 2:
            text = text[:last_period + 1]
        return True, text
    
    return True, embedding_text
```

### 3. Filter Image Extensions Không Hợp Lệ

#### A. Thêm validation trong `extract_book_images.py`

```python
# Thêm vào extract_book_images.py

VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}

def is_valid_image_url(url: str) -> bool:
    """
    Kiểm tra URL có phải ảnh hợp lệ không
    """
    if not url or pd.isna(url):
        return False
    
    try:
        parsed = urlparse(url)
        ext = Path(parsed.path).suffix.lower()
        return ext in VALID_IMAGE_EXTENSIONS
    except:
        return False

# Sử dụng trong extract_book_images():
df_with_images = df[df['ảnh bìa'].notna() & (df['ảnh bìa'] != '')].copy()
df_with_images = df_with_images[df_with_images['ảnh bìa'].apply(is_valid_image_url)]
```

#### B. Filter trong `generate_image_embeddings.py`

```python
# Thêm vào process_books() trong generate_image_embeddings.py

VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}

def is_valid_image_url(url: str) -> bool:
    """Kiểm tra URL có phải ảnh hợp lệ không"""
    if not url:
        return False
    try:
        from urllib.parse import urlparse
        from pathlib import Path
        parsed = urlparse(url)
        ext = Path(parsed.path).suffix.lower()
        return ext in VALID_IMAGE_EXTENSIONS
    except:
        return False

# Lọc sách có ảnh bìa hợp lệ
df_with_images = df[df['ảnh bìa'].notna() & (df['ảnh bìa'] != '')].copy()
df_with_images = df_with_images[df_with_images['ảnh bìa'].apply(is_valid_image_url)]

logger.info(f"  - Sách có ảnh bìa hợp lệ: {len(df_with_images)}")
logger.info(f"  - Sách có ảnh bìa không hợp lệ: {len(df) - len(df_with_images)}")
```

### 4. Cải Thiện Xử Lý Description

#### A. Loại bỏ các phần không cần thiết tốt hơn

**Trong `clean_description()` (generate_embedding_text.py):**

```python
# Thêm pattern để loại bỏ các phần marketing dư thừa
marketing_patterns = [
    r'đặt\s*mua\s*ngay.*',
    r'liên\s*hệ.*',
    r'hotline.*',
    r'website.*',
    r'facebook.*',
    # ... thêm các pattern khác
]

for pattern in marketing_patterns:
    description = re.sub(pattern, '', description, flags=re.IGNORECASE)
```

#### B. Tách và giữ lại phần quan trọng nhất

```python
def extract_main_content(description: str) -> str:
    """
    Trích xuất phần nội dung chính từ description
    Ưu tiên phần đầu (thường là mô tả chính)
    """
    if not description:
        return ""
    
    # Tách theo các marker
    sections = re.split(r'(về\s*nội\s*dung|nội\s*dung|giới\s*thiệu|mục\s*lục|trích\s*đoạn)', 
                        description, flags=re.IGNORECASE)
    
    # Lấy phần đầu (thường là mô tả chính)
    if sections:
        main_content = sections[0].strip()
        
        # Giới hạn độ dài
        words = main_content.split()
        if len(words) > 500:
            main_content = ' '.join(words[:500])
            last_period = main_content.rfind('.')
            if last_period > 250:
                main_content = main_content[:last_period + 1]
        
        return main_content
    
    return description
```

### 5. Thống Kê và Monitoring

#### A. Thêm logging chi tiết

```python
# Trong process_books(), thêm thống kê
stats = {
    'total': 0,
    'processed': 0,
    'skipped_short': 0,
    'skipped_long': 0,
    'skipped_invalid': 0,
    'word_count_dist': [],
    'char_count_dist': []
}

# Sau mỗi record, cập nhật stats
stats['total'] += 1
if not is_valid:
    stats['skipped_short'] += 1
    continue

stats['word_count_dist'].append(word_count)
stats['char_count_dist'].append(char_count)

# Cuối cùng, log thống kê
logger.info(f"Thống kê xử lý:")
logger.info(f"  - Tổng: {stats['total']}")
logger.info(f"  - Đã xử lý: {stats['processed']}")
logger.info(f"  - Bỏ qua (quá ngắn): {stats['skipped_short']}")
logger.info(f"  - Bỏ qua (quá dài): {stats['skipped_long']}")
logger.info(f"  - Word count - Mean: {np.mean(stats['word_count_dist']):.1f}, "
            f"Median: {np.median(stats['word_count_dist']):.1f}")
```

#### B. Tạo report sau khi xử lý

```python
def generate_processing_report(stats: dict, output_file: Path):
    """Tạo báo cáo chi tiết về quá trình xử lý"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("BÁO CÁO XỬ LÝ DỮ LIỆU\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Tổng số records: {stats['total']}\n")
        f.write(f"Đã xử lý thành công: {stats['processed']}\n")
        f.write(f"Bỏ qua (quá ngắn): {stats['skipped_short']}\n")
        f.write(f"Bỏ qua (quá dài): {stats['skipped_long']}\n")
        f.write(f"Bỏ qua (không hợp lệ): {stats['skipped_invalid']}\n\n")
        
        if stats['word_count_dist']:
            f.write(f"Word count distribution:\n")
            f.write(f"  Mean: {np.mean(stats['word_count_dist']):.1f}\n")
            f.write(f"  Median: {np.median(stats['word_count_dist']):.1f}\n")
            f.write(f"  Min: {np.min(stats['word_count_dist'])}\n")
            f.write(f"  Max: {np.max(stats['word_count_dist'])}\n")
```

---

## 📋 KẾ HOẠCH TRIỂN KHAI

### Phase 1: Filter và Validation (Ưu tiên cao)
1. ✅ Thêm validation cho text quá ngắn/quá dài
2. ✅ Filter image extensions không hợp lệ
3. ✅ Thêm logging chi tiết

### Phase 2: Enhancement (Ưu tiên trung bình)
1. ✅ Enhance text quá ngắn bằng thông tin bổ sung
2. ✅ Cải thiện truncate cho text quá dài
3. ✅ Cải thiện clean_description()

### Phase 3: Monitoring (Ưu tiên thấp)
1. ✅ Tạo processing report
2. ✅ Thêm metrics tracking
3. ✅ Dashboard visualization

---

## 🎯 MỤC TIÊU SAU KHI CHỈNH SỬA

### Text Embeddings
- **Min words**: ≥ 30 từ
- **Max words**: ≤ 500 từ
- **Min chars**: ≥ 200 ký tự
- **Max chars**: ≤ 3000 ký tự
- **Mean words**: ~200-250 từ (đồng đều hơn)

### Image Embeddings
- **100%** file extension hợp lệ (.jpg, .jpeg, .png, .gif, .webp, .bmp)
- **0%** file không phải ảnh (.docx, .pdf, etc.)

---

## 📝 LƯU Ý

1. **Không xóa dữ liệu gốc**: Chỉ filter trong quá trình xử lý, giữ nguyên data gốc
2. **Logging đầy đủ**: Ghi lại tất cả các record bị bỏ qua và lý do
3. **Backward compatible**: Đảm bảo code mới vẫn hoạt động với data cũ
4. **Testing**: Test kỹ với các edge cases trước khi deploy

