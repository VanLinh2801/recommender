"""
Generate image embeddings cho ảnh bìa sách từ books_clean.parquet
Sử dụng CLIP model để tạo embeddings cho ảnh bìa, phục vụ visual search và recommendation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict
from urllib.parse import urlparse
import logging
import requests
from io import BytesIO
from PIL import Image
import torch
from tqdm import tqdm
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR.parent / "data" / "processed" / "books_clean.parquet"
OUTPUT_FILE = BASE_DIR / "embedding" / "book_image_embeddings.parquet"
CACHE_DIR = BASE_DIR / "embedding" / "image_cache"

# Model config
MODEL_NAME = "openai/clip-vit-base-patch32"  # Hoặc "ViT-B/32" cho open_clip
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
MAX_RETRIES = 3
TIMEOUT = 10  # seconds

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


# ============================================================
# 1. LOAD CLIP MODEL
# ============================================================

def load_clip_model(model_name: str = MODEL_NAME, device: str = DEVICE):
    """
    Load CLIP model để encode images
    
    Args:
        model_name: Tên model (openai/clip-vit-base-patch32 hoặc ViT-B/32)
        device: Device để chạy model (cuda/cpu)
        
    Returns:
        CLIP model và processor
    """
    try:
        # Thử dùng transformers (dễ dùng hơn)
        from transformers import CLIPProcessor, CLIPModel
        
        logger.info(f"Loading CLIP model: {model_name}...")
        model = CLIPModel.from_pretrained(model_name)
        processor = CLIPProcessor.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        
        logger.info(f"✓ Model loaded on {device}")
        logger.info(f"  - Embedding dimension: {model.config.projection_dim}")
        
        return model, processor, "transformers"
        
    except ImportError:
        # Fallback: dùng open_clip
        try:
            import open_clip
            
            logger.info(f"Loading CLIP model (open_clip): {model_name}...")
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name.split('/')[-1] if '/' in model_name else model_name,
                pretrained='openai',
                device=device
            )
            model.eval()
            
            logger.info(f"✓ Model loaded on {device}")
            logger.info(f"  - Embedding dimension: {model.visual.output_dim}")
            
            return model, preprocess, "open_clip"
            
        except ImportError:
            raise ImportError(
                "Cần cài đặt một trong hai: "
                "pip install transformers torch torchvision "
                "HOẶC pip install open-clip-torch"
            )


# ============================================================
# 2. DOWNLOAD VÀ PREPROCESS IMAGE
# ============================================================

def download_image(url: str, max_retries: int = MAX_RETRIES, timeout: int = TIMEOUT) -> Optional[Image.Image]:
    """
    Download ảnh từ URL
    
    Args:
        url: URL của ảnh
        max_retries: Số lần retry tối đa
        timeout: Timeout cho request (seconds)
        
    Returns:
        PIL Image hoặc None nếu lỗi
    """
    if not url or pd.isna(url):
        return None
    
    # Kiểm tra cache
    cache_file = CACHE_DIR / f"{hash(url)}.jpg"
    if cache_file.exists():
        try:
            return Image.open(cache_file).convert('RGB')
        except Exception as e:
            logger.debug(f"Error loading cached image: {e}")
    
    # Download từ URL
    for attempt in range(max_retries):
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()
            
            # Load image
            img = Image.open(BytesIO(response.content)).convert('RGB')
            
            # Cache image
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            try:
                img.save(cache_file, 'JPEG', quality=85)
            except Exception:
                pass  # Ignore cache errors
            
            return img
            
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)  # Wait before retry
                continue
            logger.debug(f"Error downloading image from {url}: {e}")
            return None
    
    return None


def preprocess_image(image: Image.Image, processor, library: str) -> torch.Tensor:
    """
    Preprocess image cho CLIP model
    
    Args:
        image: PIL Image
        processor: CLIP processor hoặc preprocess function
        library: "transformers" hoặc "open_clip"
        
    Returns:
        Preprocessed image tensor
    """
    if library == "transformers":
        # Transformers CLIP
        inputs = processor(images=image, return_tensors="pt")
        return inputs['pixel_values']
    else:
        # open_clip
        return processor(image).unsqueeze(0)


# ============================================================
# 3. GENERATE IMAGE EMBEDDINGS
# ============================================================

def encode_image_batch(
    images: List[Image.Image],
    model,
    processor,
    library: str,
    device: str = DEVICE
) -> np.ndarray:
    """
    Encode batch images thành embeddings
    
    Args:
        images: List các PIL Images
        model: CLIP model
        processor: CLIP processor
        library: "transformers" hoặc "open_clip"
        device: Device để chạy model
        
    Returns:
        Numpy array embeddings (batch_size, embedding_dim)
    """
    if not images:
        return np.array([])
    
    # Preprocess images
    if library == "transformers":
        # Transformers CLIP
        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs['pixel_values'].to(device)
        
        with torch.no_grad():
            image_features = model.get_image_features(pixel_values=pixel_values)
            # Normalize embeddings
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
        
    else:
        # open_clip
        import open_clip
        
        # Preprocess từng image
        image_tensors = []
        for img in images:
            preprocessed = processor(img).unsqueeze(0)
            image_tensors.append(preprocessed)
        
        # Batch process
        image_tensor = torch.cat(image_tensors, dim=0).to(device)
        
        with torch.no_grad():
            image_features = model.encode_image(image_tensor)
            # Normalize embeddings
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()


# ============================================================
# 4. MAIN PROCESSING FUNCTION
# ============================================================

def process_books(
    input_file: Path,
    output_file: Path,
    model_name: str = MODEL_NAME,
    batch_size: int = BATCH_SIZE,
    device: str = DEVICE,
    skip_existing: bool = True
):
    """
    Đọc file parquet, download ảnh bìa, và generate embeddings
    
    Args:
        input_file: Đường dẫn đến books_clean.parquet
        output_file: Đường dẫn để lưu embeddings parquet
        model_name: Tên CLIP model
        batch_size: Batch size cho encoding
        device: Device để chạy model
        skip_existing: Bỏ qua nếu file output đã tồn tại
    """
    logger.info(f"📖 Đọc dữ liệu từ {input_file}")
    
    if not input_file.exists():
        raise FileNotFoundError(f"File không tồn tại: {input_file}")
    
    # Kiểm tra file output đã tồn tại chưa
    if skip_existing and output_file.exists():
        logger.info(f"⚠ File output đã tồn tại: {output_file}")
        logger.info("  Sử dụng --force để ghi đè hoặc xóa file cũ")
        return
    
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
    
    # Load model
    model, processor, library = load_clip_model(model_name, device)
    
    # Lấy embedding dimension
    if library == "transformers":
        embedding_dim = model.config.projection_dim
    else:
        embedding_dim = model.visual.output_dim
    
    logger.info(f"  - Embedding dimension: {embedding_dim}")
    logger.info(f"  - Batch size: {batch_size}")
    
    # Tạo thư mục output
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Process từng batch
    all_embeddings = []
    all_book_ids = []
    failed_count = 0
    
    logger.info("\n📥 Downloading và encoding images...")
    
    for i in tqdm(range(0, len(df_with_images), batch_size), desc="Processing"):
        batch_df = df_with_images.iloc[i:i+batch_size]
        
        # Download images
        images = []
        batch_book_ids = []
        
        for idx, row in batch_df.iterrows():
            book_id = int(row['id'])
            image_url = row['ảnh bìa']
            
            img = download_image(image_url)
            if img is not None:
                images.append(img)
                batch_book_ids.append(book_id)
            else:
                failed_count += 1
                logger.debug(f"Failed to download image for book_id {book_id}")
        
        # Encode batch nếu có images
        if images:
            try:
                embeddings = encode_image_batch(images, model, processor, library, device)
                
                # Lưu embeddings
                for j, book_id in enumerate(batch_book_ids):
                    all_embeddings.append(embeddings[j].tolist())
                    all_book_ids.append(book_id)
                    
            except Exception as e:
                logger.error(f"Error encoding batch {i//batch_size + 1}: {e}")
                failed_count += len(images)
    
    logger.info(f"\n✓ Đã xử lý {len(all_embeddings)} ảnh thành công")
    logger.info(f"  - Thất bại: {failed_count} ảnh")
    
    if len(all_embeddings) == 0:
        logger.warning("⚠ Không có embedding nào được tạo!")
        return
    
    # Lưu vào parquet
    logger.info(f"\n💾 Lưu embeddings vào {output_file}...")
    df_embeddings = pd.DataFrame({
        'book_id': all_book_ids,
        'embedding': all_embeddings
    })
    
    df_embeddings.to_parquet(output_file, index=False, compression='snappy')
    
    file_size_mb = output_file.stat().st_size / (1024 ** 2)
    logger.info(f"✓ Đã lưu {len(df_embeddings)} embeddings")
    logger.info(f"  - File size: {file_size_mb:.2f} MB")
    logger.info(f"  - Embedding dimension: {embedding_dim}")
    
    logger.info("\n" + "=" * 50)
    logger.info("✅ Hoàn thành!")
    logger.info(f"  - Tổng số embeddings: {len(all_embeddings)}")
    logger.info(f"  - Thất bại: {failed_count}")
    logger.info(f"  - File output: {output_file}")
    logger.info("=" * 50)


def main():
    """
    Hàm main để chạy script
    """
    import sys
    
    # Parse arguments
    force = "--force" in sys.argv
    skip_existing = not force
    
    try:
        process_books(
            INPUT_FILE,
            OUTPUT_FILE,
            skip_existing=skip_existing
        )
    except Exception as e:
        logger.error(f"❌ Lỗi: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

