"""
Generate image embeddings trên Google Colab
Upload file book_images_list.csv lên Colab và chạy script này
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
import os

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths (Colab)
INPUT_FILE = "/content/book_images_list.csv"  # Upload file này lên Colab
OUTPUT_FILE = "/content/book_image_embeddings.parquet"
CACHE_DIR = "/content/image_cache"

# Model config
MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32  # Có thể tăng trên Colab GPU
MAX_RETRIES = 3
TIMEOUT = 10

# Valid image extensions
VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp'}


def is_valid_image_url(url: str) -> bool:
    """Kiểm tra URL có phải ảnh hợp lệ không"""
    if not url or pd.isna(url):
        return False
    try:
        parsed = urlparse(str(url))
        ext = Path(parsed.path).suffix.lower()
        return ext in VALID_IMAGE_EXTENSIONS
    except:
        return False


def load_clip_model(model_name: str = MODEL_NAME, device: str = DEVICE):
    """Load CLIP model"""
    try:
        from transformers import CLIPProcessor, CLIPModel
        
        logger.info(f"Loading CLIP model: {model_name}...")
        model = CLIPModel.from_pretrained(model_name)
        processor = CLIPProcessor.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        
        logger.info(f"✓ Model loaded on {device}")
        return model, processor, "transformers"
    except ImportError:
        raise ImportError("Cần cài đặt: pip install transformers torch torchvision")


def download_image(url: str, max_retries: int = MAX_RETRIES, timeout: int = TIMEOUT) -> Optional[Image.Image]:
    """Download ảnh từ URL"""
    if not url or pd.isna(url):
        return None
    
    # Check cache
    cache_file = Path(CACHE_DIR) / f"{hash(url)}.jpg"
    if cache_file.exists():
        try:
            return Image.open(cache_file).convert('RGB')
        except:
            pass
    
    # Download
    for attempt in range(max_retries):
        try:
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(url, headers=headers, timeout=timeout, stream=True)
            response.raise_for_status()
            
            img = Image.open(BytesIO(response.content)).convert('RGB')
            
            # Cache
            Path(CACHE_DIR).mkdir(parents=True, exist_ok=True)
            try:
                img.save(cache_file, 'JPEG', quality=85)
            except:
                pass
            
            return img
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            logger.debug(f"Error downloading {url}: {e}")
            return None
    
    return None


def encode_image_batch(images: List[Image.Image], model, processor, library: str, device: str = DEVICE) -> np.ndarray:
    """Encode batch images thành embeddings"""
    if not images:
        return np.array([])
    
    if library == "transformers":
        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs['pixel_values'].to(device)
        
        with torch.no_grad():
            image_features = model.get_image_features(pixel_values=pixel_values)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()
    else:
        raise ValueError("Only transformers library supported")


def main():
    """Main function"""
    import sys
    
    force = "--force" in sys.argv
    skip_existing = not force
    
    logger.info("=" * 80)
    logger.info("GENERATE IMAGE EMBEDDINGS - GOOGLE COLAB")
    logger.info("=" * 80)
    
    # Check input file
    if not os.path.exists(INPUT_FILE):
        logger.error(f"❌ File không tồn tại: {INPUT_FILE}")
        logger.info("📤 Hãy upload file book_images_list.csv lên Colab:")
        logger.info("   1. Click vào folder icon bên trái")
        logger.info("   2. Upload file: recommend/embedding/book_images_list.csv")
        logger.info("   3. Đổi tên thành: book_images_list.csv trong /content/")
        return
    
    # Read CSV
    logger.info(f"📖 Đọc dữ liệu từ {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    logger.info(f"✓ Đã đọc {len(df)} records")
    
    # Filter valid images
    df = df[df['cover_image'].apply(is_valid_image_url)]
    logger.info(f"✓ Còn {len(df)} ảnh hợp lệ")
    
    if len(df) == 0:
        logger.error("❌ Không có ảnh hợp lệ!")
        return
    
    # Check output
    if skip_existing and os.path.exists(OUTPUT_FILE):
        logger.info(f"⚠ File output đã tồn tại: {OUTPUT_FILE}")
        logger.info("  Sử dụng --force để ghi đè")
        return
    
    # Load model
    model, processor, library = load_clip_model()
    embedding_dim = model.config.projection_dim
    logger.info(f"  - Embedding dimension: {embedding_dim}")
    
    # Process
    all_embeddings = []
    all_book_ids = []
    failed_count = 0
    
    logger.info("\n📥 Downloading và encoding images...")
    
    for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Processing"):
        batch_df = df.iloc[i:i+BATCH_SIZE]
        
        images = []
        batch_book_ids = []
        
        for idx, row in batch_df.iterrows():
            book_id = int(row['book_id'])
            image_url = row['cover_image']
            
            img = download_image(image_url)
            if img is not None:
                images.append(img)
                batch_book_ids.append(book_id)
            else:
                failed_count += 1
        
        if images:
            try:
                embeddings = encode_image_batch(images, model, processor, library, DEVICE)
                
                for j, book_id in enumerate(batch_book_ids):
                    all_embeddings.append(embeddings[j].tolist())
                    all_book_ids.append(book_id)
            except Exception as e:
                logger.error(f"Error encoding batch: {e}")
                failed_count += len(images)
    
    logger.info(f"\n✓ Đã xử lý {len(all_embeddings)} ảnh thành công")
    logger.info(f"  - Thất bại: {failed_count} ảnh")
    
    if len(all_embeddings) == 0:
        logger.error("❌ Không có embedding nào được tạo!")
        return
    
    # Save
    logger.info(f"\n💾 Lưu embeddings vào {OUTPUT_FILE}...")
    df_embeddings = pd.DataFrame({
        'book_id': all_book_ids,
        'embedding': all_embeddings
    })
    
    df_embeddings.to_parquet(OUTPUT_FILE, index=False, compression='snappy')
    
    file_size_mb = os.path.getsize(OUTPUT_FILE) / (1024 ** 2)
    logger.info(f"✓ Đã lưu {len(df_embeddings)} embeddings")
    logger.info(f"  - File size: {file_size_mb:.2f} MB")
    logger.info(f"  - File location: {OUTPUT_FILE}")
    logger.info("\n📥 Bạn có thể download file này từ Colab:")
    logger.info("   - Click phải vào file → Download")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()

