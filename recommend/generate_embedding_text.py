"""
Generate embedding_text for books from books_clean.parquet
Tạo trường embedding_text (tiếng Việt) cho mỗi cuốn sách, dùng làm đầu vào cho mô hình embedding
phục vụ semantic search và recommendation system.
"""

import pandas as pd
import re
import json
import unicodedata
from pathlib import Path
from typing import Optional, Tuple
import logging
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
# Data folder is at project root, not in recommend folder
INPUT_FILE = BASE_DIR.parent / "data" / "processed" / "books_clean.parquet"
OUTPUT_FILE = BASE_DIR.parent / "data" / "processed" / "books_embedding_text.jsonl"
REPORT_FILE = BASE_DIR / "visualize" / "text" / "processing_report.txt"

# Validation thresholds
MIN_WORDS = 30
MIN_CHARS = 200
MAX_WORDS = 500
MAX_CHARS = 3000


# ============================================================
# 1. XỬ LÝ TITLE (BẮT BUỘC)
# ============================================================

def clean_title(title: str) -> str:
    """
    Loại bỏ các thông tin không mang ngữ nghĩa nội dung:
    - định dạng sản phẩm (bìa cứng, bìa mềm, tái bản, combo…)
    - quà tặng (tặng kèm, postcard, bookmark…)
    - cụm marketing dư thừa (siêu đẳng, bí kíp, hot, bestseller… nếu không mang nghĩa nội dung)
    
    Giữ lại phần tiêu đề thể hiện chủ đề chính của sách.
    Kết quả phải ngắn gọn, giống "tên khái niệm" hơn là tên sản phẩm bán hàng.
    """
    if not title or pd.isna(title):
        return ""
    
    title = str(title).strip()
    
    # Loại bỏ các pattern về định dạng sản phẩm (không cần dấu gạch ngang)
    patterns_to_remove = [
        # Định dạng sản phẩm (với hoặc không có dấu gạch ngang)
        r'\s*[-–—]?\s*bìa\s*cứng\s*', r'\s*[-–—]?\s*bìa\s*mềm\s*', 
        r'\s*[-–—]?\s*hardcover\s*', r'\s*[-–—]?\s*paperback\s*',
        r'\s*[-–—]?\s*tái\s*bản\s*\d*\s*', r'\s*[-–—]?\s*reprint\s*\d*\s*',
        r'\s*[-–—]?\s*combo\s*', r'\s*[-–—]?\s*bộ\s*',
        r'\s*[-–—]?\s*set\s*', r'\s*[-–—]?\s*pack\s*',
        
        # Quà tặng (loại bỏ cả phần sau)
        r'\s*[-–—]?\s*tặng\s*kèm\s*.*', r'\s*[-–—]?\s*gift\s*.*',
        r'\s*[-–—]?\s*postcard\s*.*', r'\s*[-–—]?\s*bookmark\s*.*',
        r'\s*[-–—]?\s*kèm\s*.*',
        
        # Marketing dư thừa (chỉ loại bỏ nếu đứng cuối)
        r'\s*[-–—]?\s*siêu\s*đẳng\s*$', r'\s*[-–—]?\s*best\s*seller\s*$',
        r'\s*[-–—]?\s*hot\s*$', r'\s*[-–—]?\s*new\s*$',
    ]
    
    for pattern in patterns_to_remove:
        title = re.sub(pattern, ' ', title, flags=re.IGNORECASE)
    
    # Loại bỏ các cụm trong ngoặc đơn nếu chứa thông tin không cần thiết
    # Giữ lại nếu là thông tin quan trọng (ví dụ: tên tác giả, số tập)
    title = re.sub(r'\s*\([^)]*(?:tái\s*bản|reprint|bìa\s*cứng|bìa\s*mềm|tặng\s*kèm|combo|set)[^)]*\)\s*', 
                   ' ', title, flags=re.IGNORECASE)
    
    # Loại bỏ các cụm từ marketing ở đầu (nếu có)
    title = re.sub(r'^(bộ\s+|combo\s+|set\s+)', '', title, flags=re.IGNORECASE)
    
    # Loại bỏ ngoặc đơn trống hoặc chỉ chứa khoảng trắng
    title = re.sub(r'\(\s*\)', '', title)
    
    # Loại bỏ dấu gạch ngang thừa ở đầu/cuối
    title = re.sub(r'^[-–—\s]+', '', title)
    title = re.sub(r'[-–—\s]+$', '', title)
    
    # Loại bỏ khoảng trắng thừa
    title = re.sub(r'\s+', ' ', title).strip()
    
    return title


# ============================================================
# 2. XỬ LÝ DESCRIPTION
# ============================================================

def clean_description(description: str) -> str:
    """
    Giữ lại phần mô tả NỘI DUNG CHÍNH của sách.
    Loại bỏ hoặc rút gọn:
    - phần giới thiệu quá dài về tác giả
    - danh sách danh xưng, thành tích cá nhân
    - nội dung quảng bá không liên quan trực tiếp đến nội dung sách
    
    KHÔNG rút gọn quá mức - description sau xử lý vẫn phải phản ánh đầy đủ chủ đề và phạm vi nội dung.
    Không paraphrase mạnh, ưu tiên giữ văn phong gốc.
    """
    if not description or pd.isna(description):
        return ""
    
    description = str(description).strip()
    
    # Tách description thành các phần
    # Thường có pattern: "Về tác giả:", "Về nội dung:", "MỤC LỤC:", "TRÍCH ĐOẠN SÁCH:"
    
    # Tìm phần "Về nội dung:" hoặc "Nội dung:" và giữ lại từ đó
    content_markers = [
        r'về\s*nội\s*dung\s*:',
        r'nội\s*dung\s*:',
        r'về\s*cuốn\s*sách\s*:',
        r'giới\s*thiệu\s*:',
    ]
    
    for marker in content_markers:
        match = re.search(marker, description, re.IGNORECASE)
        if match:
            description = description[match.end():].strip()
            break
    
    # Loại bỏ phần "Về tác giả:" và nội dung sau đó (nếu có)
    author_markers = [
        r'về\s*tác\s*giả\s*:',
        r'tác\s*giả\s*:',
    ]
    
    for marker in author_markers:
        # Tìm vị trí bắt đầu phần tác giả
        match = re.search(marker, description, re.IGNORECASE)
        if match:
            # Tìm phần tiếp theo (có thể là "Về nội dung:" hoặc kết thúc)
            next_section = re.search(r'(về\s*nội\s*dung|nội\s*dung|mục\s*lục|trích\s*đoạn)', 
                                     description[match.end():], re.IGNORECASE)
            if next_section:
                # Giữ phần trước "Về tác giả:" và phần sau section tiếp theo
                before_author = description[:match.start()].strip()
                after_next = description[match.end() + next_section.start():].strip()
                description = (before_author + " " + after_next).strip()
            else:
                # Chỉ loại bỏ phần tác giả, giữ phần trước
                description = description[:match.start()].strip()
            break
    
    # Loại bỏ các phần không liên quan đến nội dung chính
    # Loại bỏ "MỤC LỤC:" và nội dung sau đó (thường là danh sách)
    toc_markers = [
        r'mục\s*lục\s*:',
        r'mục\s*lục\s*',
    ]
    
    for marker in toc_markers:
        match = re.search(marker, description, re.IGNORECASE)
        if match:
            # Tìm phần tiếp theo có thể là "TRÍCH ĐOẠN" hoặc kết thúc
            next_section = re.search(r'(trích\s*đoạn|về\s*tác\s*giả|lời\s*bạt|đọc\s*thêm|danh\s*mục|tham\s*khảo|lời\s*cảm)', 
                                     description[match.end():], re.IGNORECASE)
            if next_section:
                before_toc = description[:match.start()].strip()
                after_next = description[match.end() + next_section.start():].strip()
                description = (before_toc + " " + after_next).strip()
            else:
                description = description[:match.start()].strip()
            break
    
    # Loại bỏ các phần khác không liên quan
    # Loại bỏ "TRÍCH ĐOẠN SÁCH:" và phần sau nếu quá dài
    excerpt_markers = [
        r'trích\s*đoạn\s*sách\s*:',
        r'trích\s*đoạn\s*:',
    ]
    
    for marker in excerpt_markers:
        match = re.search(marker, description, re.IGNORECASE)
        if match:
            # Giữ lại phần trước "TRÍCH ĐOẠN" vì đó là phần mô tả chính
            description = description[:match.start()].strip()
            break
    
    # Loại bỏ các phần cuối không cần thiết
    end_markers = [
        r'lời\s*bạt.*',
        r'đọc\s*thêm.*',
        r'danh\s*mục\s*tham\s*khảo.*',
        r'lời\s*cảm\s*ơn.*',
        r'về\s*tác\s*giả.*',
    ]
    
    for marker in end_markers:
        match = re.search(marker, description, re.IGNORECASE)
        if match:
            description = description[:match.start()].strip()
            break
    
    # Loại bỏ các danh sách danh xưng, thành tích (thường có dấu gạch đầu dòng hoặc số)
    # Loại bỏ các dòng chỉ chứa tên tác giả và danh xưng
    lines = description.split('\n')
    cleaned_lines = []
    skip_author_section = False
    
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            if cleaned_lines:  # Giữ khoảng trắng giữa các đoạn
                cleaned_lines.append('')
            continue
        
        # Bỏ qua các dòng chỉ là danh xưng/tên tác giả (thường ngắn và có dấu phẩy)
        if re.match(r'^[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ][^.]{0,100}(,|;|và|and).*$', line):
            # Có thể là danh sách danh xưng, nhưng cần kiểm tra kỹ hơn
            # Chỉ bỏ qua nếu dòng này rất ngắn và có nhiều dấu phẩy
            if len(line) < 150 and line.count(',') >= 2:
                continue
        
        # Bỏ qua các dòng chỉ là "Author, Speaker, Educator..." (tiếng Anh)
        if re.match(r'^(Author|Speaker|Educator|Researcher|Trainer|Coach|Mentor).*$', line, re.IGNORECASE):
            if len(line) < 200:  # Chỉ bỏ qua nếu ngắn
                continue
        
        cleaned_lines.append(line)
    
    description = ' '.join(cleaned_lines)
    
    # Loại bỏ các phần marketing và liên hệ
    marketing_patterns = [
        r'đặt\s*mua\s*ngay.*',
        r'liên\s*hệ.*',
        r'hotline.*',
        r'website.*',
        r'facebook.*',
        r'email.*',
        r'phone.*',
        r'số\s*điện\s*thoại.*',
        r'địa\s*chỉ.*',
    ]
    
    for pattern in marketing_patterns:
        description = re.sub(pattern, '', description, flags=re.IGNORECASE)
    
    # Loại bỏ khoảng trắng thừa
    description = re.sub(r'\s+', ' ', description).strip()
    
    # Loại bỏ các đoạn lặp lại (nếu có)
    # Giữ lại description gốc nhưng đã loại bỏ phần tác giả
    
    return description


# ============================================================
# 3. XÂY DỰNG embedding_text
# ============================================================

def build_embedding_text(clean_title: str, category: str, clean_description: str) -> str:
    """
    Xây dựng embedding_text từ clean_title, category, và clean_description.
    
    Yêu cầu:
    - embedding_text phải là một đoạn văn xuôi mạch lạc, tiếng Việt
    - Title PHẢI xuất hiện trong embedding_text, nhưng không được đứng một mình
    - Title đóng vai trò "semantic anchor", không lấn át description
    - Phải kết hợp cả: clean_title, category, clean_description
    
    Không thêm thông tin suy đoán, không đưa metadata định danh.
    Không dùng bullet point, chỉ dùng văn xuôi.
    """
    # Xử lý các giá trị None/NaN
    clean_title = clean_title if clean_title and not pd.isna(clean_title) else ""
    category = category if category and not pd.isna(category) else ""
    clean_description = clean_description if clean_description and not pd.isna(clean_description) else ""
    
    # Nếu không có title, không thể tạo embedding_text
    if not clean_title:
        return ""
    
    # Xây dựng embedding_text
    parts = []
    
    # Phần mở đầu với title và category
    if category:
        parts.append(f'Cuốn sách "{clean_title}" thuộc thể loại {category}.')
    else:
        parts.append(f'Cuốn sách "{clean_title}".')
    
    # Phần mô tả nội dung
    if clean_description:
        # Rút ngắn description nếu quá dài (giữ lại khoảng 400-500 từ đầu - đã điều chỉnh)
        desc_words = clean_description.split()
        if len(desc_words) > 500:  # Giảm từ 800 xuống 500
            clean_description = ' '.join(desc_words[:500])
            # Đảm bảo kết thúc ở câu hoàn chỉnh
            last_period = clean_description.rfind('.')
            if last_period > 250:  # Nếu có dấu chấm ở nửa sau
                clean_description = clean_description[:last_period + 1]
        
        parts.append(f'Nội dung chính của sách tập trung vào {clean_description.lower()}')
        
        # Thêm câu kết nếu description đủ dài
        if len(clean_description.split()) > 100:
            parts.append('đề cập đến các chủ đề và kiến thức liên quan được trình bày trong sách.')
    else:
        # Nếu không có description, vẫn tạo embedding_text cơ bản
        parts.append('Sách trình bày các nội dung và kiến thức liên quan đến chủ đề được đề cập trong tiêu đề.')
    
    embedding_text = ' '.join(parts)
    
    # Đảm bảo title xuất hiện trong text (đã có ở phần đầu)
    # Nhưng cần đảm bảo không chỉ có title
    
    return embedding_text


# ============================================================
# 4. CHUẨN HÓA TEXT
# ============================================================

def normalize_text(text: str) -> str:
    """
    Chuẩn hóa text trước khi ghi output:
    - lowercase
    - strip khoảng trắng thừa
    - chuẩn hóa unicode tiếng Việt (NFC)
    - loại bỏ ký tự đặc biệt không cần thiết
    """
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    
    # Chuẩn hóa unicode (NFC)
    text = unicodedata.normalize('NFC', text)
    
    # Lowercase
    text = text.lower()
    
    # Loại bỏ ký tự đặc biệt không cần thiết (giữ lại dấu câu cơ bản)
    # Giữ: chữ cái, số, dấu câu tiếng Việt, khoảng trắng, dấu ngoặc kép
    text = re.sub(r'[^\w\s\u00C0-\u1EF9.,;:!?()\-"\'\u201C\u201D\u2018\u2019]', ' ', text, flags=re.UNICODE)
    
    # Loại bỏ khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text)
    
    # Strip
    text = text.strip()
    
    return text


# ============================================================
# 5. VALIDATION VÀ ENHANCEMENT
# ============================================================

def validate_embedding_text(embedding_text: str, 
                           min_words: int = MIN_WORDS, 
                           min_chars: int = MIN_CHARS,
                           max_words: int = MAX_WORDS,
                           max_chars: int = MAX_CHARS) -> Tuple[bool, str, str]:
    """
    Validate và truncate embedding text nếu cần
    
    Args:
        embedding_text: Text cần validate
        min_words: Số từ tối thiểu
        min_chars: Số ký tự tối thiểu
        max_words: Số từ tối đa
        max_chars: Số ký tự tối đa
        
    Returns:
        (is_valid, processed_text, reason)
    """
    if not embedding_text:
        return False, "", "empty"
    
    words = embedding_text.split()
    word_count = len(words)
    char_count = len(embedding_text)
    
    # Quá ngắn
    if word_count < min_words or char_count < min_chars:
        return False, embedding_text, f"too_short ({word_count} words, {char_count} chars)"
    
    # Quá dài - truncate
    processed_text = embedding_text
    reason = "valid"
    
    if word_count > max_words:
        words = words[:max_words]
        # Đảm bảo kết thúc ở câu hoàn chỉnh
        processed_text = ' '.join(words)
        last_period = processed_text.rfind('.')
        if last_period > max_words // 2:
            processed_text = processed_text[:last_period + 1]
        reason = f"truncated_words ({word_count} -> {len(processed_text.split())} words)"
    
    if len(processed_text) > max_chars:
        processed_text = processed_text[:max_chars]
        last_period = processed_text.rfind('.')
        if last_period > max_chars // 2:
            processed_text = processed_text[:last_period + 1]
        reason = f"truncated_chars ({char_count} -> {len(processed_text)} chars)"
    
    return True, processed_text, reason


def enhance_short_text(clean_title: str, category: str, author: str, 
                      clean_description: str, min_words: int = MIN_WORDS) -> str:
    """
    Bổ sung thông tin cho text quá ngắn
    """
    base_text = build_embedding_text(clean_title, category, clean_description)
    
    if len(base_text.split()) >= min_words:
        return base_text
    
    # Bổ sung thông tin
    parts = [base_text]
    
    if author and pd.notna(author) and str(author).strip():
        parts.append(f"Tác giả của cuốn sách là {str(author).strip()}.")
    
    if category:
        # Thêm mô tả generic về thể loại
        category_descriptions = {
            'tiểu thuyết': 'đây là một tác phẩm văn học hư cấu với cốt truyện và nhân vật được xây dựng chi tiết',
            'kỹ năng sống': 'sách cung cấp các kỹ năng và kiến thức thực tế để cải thiện cuộc sống',
            'truyện ngắn - tản văn': 'đây là tập hợp các tác phẩm văn học ngắn gọn và súc tích',
            'tôn giáo': 'sách đề cập đến các vấn đề tôn giáo và tâm linh',
            'lịch sử': 'sách trình bày các sự kiện và nhân vật lịch sử',
            'y học': 'sách cung cấp kiến thức về sức khỏe và y học',
            'tâm lý': 'sách khám phá các vấn đề tâm lý học và hành vi con người',
            'quản trị - lãnh đạo': 'sách hướng dẫn về quản lý và lãnh đạo trong công việc',
            'marketing - bán hàng': 'sách cung cấp kiến thức về marketing và bán hàng',
        }
        if category in category_descriptions:
            parts.append(f"Đây là {category_descriptions[category]}.")
    
    enhanced_text = ' '.join(parts)
    
    # Nếu vẫn quá ngắn, thêm mô tả generic
    if len(enhanced_text.split()) < min_words:
        enhanced_text += " Cuốn sách này cung cấp thông tin và kiến thức hữu ích cho độc giả quan tâm đến chủ đề được đề cập."
    
    return enhanced_text


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def process_books(input_file: Path, output_file: Path):
    """
    Đọc file parquet, xử lý từng cuốn sách và ghi ra file JSONL.
    """
    logger.info(f"Đọc dữ liệu từ {input_file}")
    
    if not input_file.exists():
        raise FileNotFoundError(f"File không tồn tại: {input_file}")
    
    # Đọc parquet file
    df = pd.read_parquet(input_file, engine='pyarrow')
    logger.info(f"Đã đọc {len(df)} cuốn sách")
    
    # Kiểm tra các cột cần thiết
    required_columns = ['id', 'tiêu đề', 'mô tả', 'thể loại']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Thiếu các cột: {missing_columns}")
    
    # Tạo thư mục output nếu chưa có
    output_file.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Xử lý từng cuốn sách
    stats = {
        'total': 0,
        'processed': 0,
        'skipped_no_title': 0,
        'skipped_short': 0,
        'skipped_long': 0,
        'skipped_other': 0,
        'enhanced': 0,
        'truncated': 0,
        'word_count_dist': [],
        'char_count_dist': []
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            try:
                stats['total'] += 1
                book_id = int(row['id'])
                title = row['tiêu đề']
                description = row['mô tả']
                category = row['thể loại']
                author = row.get('tác giả', '')
                
                # Xử lý title
                clean_title_result = clean_title(title)
                if not clean_title_result:
                    logger.debug(f"Bỏ qua sách ID {book_id}: không có title sau khi clean")
                    stats['skipped_no_title'] += 1
                    continue
                
                # Xử lý description
                clean_description_result = clean_description(description)
                
                # Xây dựng embedding_text
                embedding_text = build_embedding_text(
                    clean_title_result,
                    category,
                    clean_description_result
                )
                
                if not embedding_text:
                    logger.debug(f"Bỏ qua sách ID {book_id}: không tạo được embedding_text")
                    stats['skipped_other'] += 1
                    continue
                
                # Kiểm tra nếu quá ngắn, thử enhance
                word_count = len(embedding_text.split())
                if word_count < MIN_WORDS:
                    embedding_text = enhance_short_text(
                        clean_title_result, category, author, clean_description_result
                    )
                    stats['enhanced'] += 1
                
                # Chuẩn hóa text
                embedding_text_normalized = normalize_text(embedding_text)
                
                # Validate và truncate nếu cần
                is_valid, processed_text, reason = validate_embedding_text(embedding_text_normalized)
                
                if not is_valid:
                    if "too_short" in reason:
                        logger.debug(f"Bỏ qua sách ID {book_id}: {reason}")
                        stats['skipped_short'] += 1
                    else:
                        logger.debug(f"Bỏ qua sách ID {book_id}: {reason}")
                        stats['skipped_other'] += 1
                    continue
                
                if "truncated" in reason:
                    stats['truncated'] += 1
                    processed_text = normalize_text(processed_text)  # Re-normalize sau truncate
                
                # Ghi ra file JSONL
                output_data = {
                    "book_id": book_id,
                    "embedding_text": processed_text
                }
                
                f.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                stats['processed'] += 1
                
                # Track metrics
                final_word_count = len(processed_text.split())
                final_char_count = len(processed_text)
                stats['word_count_dist'].append(final_word_count)
                stats['char_count_dist'].append(final_char_count)
                
                if stats['processed'] % 100 == 0:
                    logger.info(f"Đã xử lý {stats['processed']} cuốn sách...")
                    
            except Exception as e:
                logger.error(f"Lỗi khi xử lý sách ID {row.get('id', 'unknown')}: {e}")
                stats['skipped_other'] += 1
                continue
    
    # Generate report
    generate_processing_report(stats, REPORT_FILE)
    
    logger.info("=" * 50)
    logger.info("Hoàn thành xử lý:")
    logger.info(f"  Tổng số: {stats['total']} cuốn sách")
    logger.info(f"  Đã xử lý: {stats['processed']} cuốn sách")
    logger.info(f"  Đã bỏ qua: {stats['skipped_no_title'] + stats['skipped_short'] + stats['skipped_long'] + stats['skipped_other']} cuốn sách")
    logger.info(f"    - Không có title: {stats['skipped_no_title']}")
    logger.info(f"    - Quá ngắn: {stats['skipped_short']}")
    logger.info(f"    - Quá dài: {stats['skipped_long']}")
    logger.info(f"    - Khác: {stats['skipped_other']}")
    logger.info(f"  Đã enhance: {stats['enhanced']} cuốn sách")
    logger.info(f"  Đã truncate: {stats['truncated']} cuốn sách")
    if stats['word_count_dist']:
        logger.info(f"  Word count - Mean: {np.mean(stats['word_count_dist']):.1f}, Median: {np.median(stats['word_count_dist']):.1f}")
    logger.info(f"  File output: {output_file}")
    logger.info(f"  Report: {REPORT_FILE}")
    logger.info("=" * 50)


def generate_processing_report(stats: dict, output_file: Path):
    """Tạo báo cáo chi tiết về quá trình xử lý"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("BÁO CÁO XỬ LÝ DỮ LIỆU - EMBEDDING TEXT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Tổng số records: {stats['total']}\n")
        f.write(f"Đã xử lý thành công: {stats['processed']}\n")
        f.write(f"Tỷ lệ thành công: {stats['processed']/stats['total']*100:.2f}%\n\n")
        
        f.write("BỎ QUA:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Không có title: {stats['skipped_no_title']}\n")
        f.write(f"Quá ngắn (<{MIN_WORDS} từ hoặc <{MIN_CHARS} ký tự): {stats['skipped_short']}\n")
        f.write(f"Quá dài (>{MAX_WORDS} từ hoặc >{MAX_CHARS} ký tự): {stats['skipped_long']}\n")
        f.write(f"Khác: {stats['skipped_other']}\n")
        f.write(f"Tổng bỏ qua: {stats['skipped_no_title'] + stats['skipped_short'] + stats['skipped_long'] + stats['skipped_other']}\n\n")
        
        f.write("XỬ LÝ ĐẶC BIỆT:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Đã enhance (bổ sung thông tin): {stats['enhanced']}\n")
        f.write(f"Đã truncate (rút ngắn): {stats['truncated']}\n\n")
        
        if stats['word_count_dist']:
            f.write("PHÂN PHỐI WORD COUNT:\n")
            f.write("-" * 80 + "\n")
            f.write(f"Mean: {np.mean(stats['word_count_dist']):.1f}\n")
            f.write(f"Median: {np.median(stats['word_count_dist']):.1f}\n")
            f.write(f"Std: {np.std(stats['word_count_dist']):.1f}\n")
            f.write(f"Min: {np.min(stats['word_count_dist'])}\n")
            f.write(f"Max: {np.max(stats['word_count_dist'])}\n")
            f.write(f"Q25: {np.percentile(stats['word_count_dist'], 25):.1f}\n")
            f.write(f"Q75: {np.percentile(stats['word_count_dist'], 75):.1f}\n\n")
        
        if stats['char_count_dist']:
            f.write("PHÂN PHỐI CHAR COUNT:\n")
            f.write("-" * 80 + "\n")
            f.write(f"Mean: {np.mean(stats['char_count_dist']):.1f}\n")
            f.write(f"Median: {np.median(stats['char_count_dist']):.1f}\n")
            f.write(f"Std: {np.std(stats['char_count_dist']):.1f}\n")
            f.write(f"Min: {np.min(stats['char_count_dist'])}\n")
            f.write(f"Max: {np.max(stats['char_count_dist'])}\n")
            f.write(f"Q25: {np.percentile(stats['char_count_dist'], 25):.1f}\n")
            f.write(f"Q75: {np.percentile(stats['char_count_dist'], 75):.1f}\n")


def main():
    """
    Hàm main để chạy script
    """
    try:
        process_books(INPUT_FILE, OUTPUT_FILE)
    except Exception as e:
        logger.error(f"Lỗi: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

