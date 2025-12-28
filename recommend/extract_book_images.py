"""
Tách riêng book_id và ảnh bìa từ books_clean.parquet
Chuẩn bị dữ liệu cho việc generate image embeddings
"""

import pandas as pd
import json
from pathlib import Path
from urllib.parse import urlparse
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR.parent / "data" / "processed" / "books_clean.parquet"
OUTPUT_FILE = BASE_DIR / "embedding" / "book_images_list.jsonl"
OUTPUT_CSV = BASE_DIR / "embedding" / "book_images_list.csv"

# Valid image extensions
VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}


def is_valid_image_url(url: str) -> bool:
    """
    Kiểm tra URL có phải ảnh hợp lệ không
    
    Args:
        url: URL của ảnh
        
    Returns:
        True nếu là ảnh hợp lệ, False nếu không
    """
    if not url or pd.isna(url):
        return False
    
    try:
        parsed = urlparse(str(url))
        ext = Path(parsed.path).suffix.lower()
        return ext in VALID_IMAGE_EXTENSIONS
    except Exception:
        return False


def extract_book_images(input_file: Path, output_jsonl: Path, output_csv: Path):
    """
    Tách riêng book_id và ảnh bìa từ file parquet
    
    Args:
        input_file: Đường dẫn đến books_clean.parquet
        output_jsonl: Đường dẫn để lưu file JSONL
        output_csv: Đường dẫn để lưu file CSV
    """
    logger.info(f"📖 Đọc dữ liệu từ {input_file}")
    
    if not input_file.exists():
        raise FileNotFoundError(f"File không tồn tại: {input_file}")
    
    # Đọc parquet file
    df = pd.read_parquet(input_file, engine='pyarrow')
    logger.info(f"✓ Đã đọc {len(df)} cuốn sách")
    
    # Kiểm tra cột ảnh bìa
    if 'ảnh bìa' not in df.columns:
        raise ValueError("Thiếu cột 'ảnh bìa' trong dữ liệu")
    
    # Lọc sách có ảnh bìa
    df_with_images = df[df['ảnh bìa'].notna() & (df['ảnh bìa'] != '')].copy()
    logger.info(f"  - Sách có ảnh bìa (trước filter): {len(df_with_images)}")
    
    # Filter chỉ lấy ảnh có extension hợp lệ
    df_with_images = df_with_images[df_with_images['ảnh bìa'].apply(is_valid_image_url)].copy()
    logger.info(f"  - Sách có ảnh bìa hợp lệ (sau filter): {len(df_with_images)}")
    logger.info(f"  - Sách không có ảnh bìa hoặc không hợp lệ: {len(df) - len(df_with_images)}")
    
    if len(df_with_images) == 0:
        logger.warning("⚠ Không có sách nào có ảnh bìa hợp lệ!")
        return
    
    # Tạo thư mục output nếu chưa có
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    # Tạo danh sách book_id và ảnh bìa
    book_images = []
    for idx, row in df_with_images.iterrows():
        book_id = int(row['id'])
        cover_image = str(row['ảnh bìa']).strip()
        
        if cover_image:
            book_images.append({
                'book_id': book_id,
                'cover_image': cover_image
            })
    
    logger.info(f"\n💾 Lưu {len(book_images)} records...")
    
    # Lưu dưới dạng JSONL
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for item in book_images:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    logger.info(f"✓ Đã lưu JSONL: {output_jsonl}")
    
    # Lưu dưới dạng CSV
    df_output = pd.DataFrame(book_images)
    df_output.to_csv(output_csv, index=False, encoding='utf-8')
    logger.info(f"✓ Đã lưu CSV: {output_csv}")
    
    # Thống kê
    logger.info("\n" + "=" * 50)
    logger.info("📊 Thống kê:")
    logger.info(f"  - Tổng số sách: {len(df)}")
    logger.info(f"  - Sách có ảnh bìa: {len(book_images)}")
    logger.info(f"  - Sách không có ảnh bìa: {len(df) - len(book_images)}")
    logger.info(f"  - Tỷ lệ có ảnh: {len(book_images)/len(df)*100:.1f}%")
    logger.info("=" * 50)
    
    # Hiển thị một vài ví dụ
    logger.info("\n📝 Ví dụ (5 records đầu tiên):")
    for i, item in enumerate(book_images[:5], 1):
        logger.info(f"  {i}. Book ID: {item['book_id']}, Image: {item['cover_image'][:80]}...")


def main():
    """
    Hàm main để chạy script
    """
    try:
        extract_book_images(INPUT_FILE, OUTPUT_FILE, OUTPUT_CSV)
        logger.info("\n✅ Hoàn thành!")
    except Exception as e:
        logger.error(f"❌ Lỗi: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

