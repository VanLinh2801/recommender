"""
Fine-tune BAAI/bge-m3 model cho dữ liệu sách tiếng Việt
Phục vụ semantic search và recommendation system

Chạy trên Google Colab Pro với GPU A100
"""

import os
import warnings
# Tắt wandb logging (không cần thiết cho training đơn giản)
os.environ['WANDB_DISABLED'] = 'true'
os.environ['WANDB_MODE'] = 'disabled'

# Suppress tokenizer regex warning (không ảnh hưởng functionality)
warnings.filterwarnings('ignore', message='.*incorrect regex pattern.*')
warnings.filterwarnings('ignore', message='.*fix_mistral_regex.*')
warnings.filterwarnings('ignore', category=UserWarning, module='transformers')
# Suppress transformers warnings
import logging as py_logging
py_logging.getLogger("transformers").setLevel(py_logging.ERROR)

import json
import re
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses
from transformers import AutoTokenizer
import numpy as np
from tqdm import tqdm
import logging

# Setup logging trước
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import NoDuplicatesDataLoader, fallback to regular DataLoader if not available
try:
    from sentence_transformers.datasets import NoDuplicatesDataLoader
    HAS_NO_DUPLICATES_LOADER = True
except ImportError:
    HAS_NO_DUPLICATES_LOADER = False
    logger.warning("NoDuplicatesDataLoader not available, using regular DataLoader")

# ============================================
# 1. CẤU HÌNH
# ============================================

# Đường dẫn input
INPUT_JSONL = "/content/books_embedding_text.jsonl"

# Đường dẫn output
# Model tạm thời (không lưu vào Drive)
TEMP_MODEL_DIR = "/content/temp_bge_m3_model"
# Embeddings output (lưu vào Drive - chỉ embeddings và mapping)
OUTPUT_DIR = "/content/drive/MyDrive/bge_m3_vietnamese_embedding"
EMBEDDINGS_FILE = os.path.join(OUTPUT_DIR, "book_embeddings.parquet")
MAPPING_FILE = os.path.join(OUTPUT_DIR, "book_id_mapping.json")

# Model base
MODEL_NAME = "BAAI/bge-m3"

# Hyperparameters
BATCH_SIZE = 16  # Giảm xuống để tránh OOM (có thể tăng nếu GPU memory cho phép)
GRADIENT_ACCUMULATION_STEPS = 4  # Gradient accumulation để mô phỏng batch size lớn hơn
EPOCHS = 1  # Tự động điều chỉnh dựa trên dataset size
LEARNING_RATE = 2e-5
MAX_SEQUENCE_LENGTH = 512
WARMUP_STEPS_RATIO = 0.1  # 10% của total steps
USE_FP16 = True  # Mixed precision training
AUTO_CLEAR_CACHE = True  # Tự động clear GPU cache trước khi training

# Text filtering thresholds
MIN_TEXT_LENGTH = 10  # Loại bỏ text quá ngắn (characters)
MAX_TEXT_LENGTH = 2710  # Loại bỏ text quá dài (characters) - đã tăng từ 2000 để giữ lại 100% mẫu (Max trong data: 2702 chars)

# ============================================
# 2. MOUNT GOOGLE DRIVE
# ============================================

def mount_google_drive():
    """Mount Google Drive để lưu model"""
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        logger.info("✓ Google Drive mounted successfully")
    except ImportError:
        logger.warning("⚠ Not running on Colab, skipping Drive mount")
        # Tạo local output dir nếu không phải Colab
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Đảm bảo output directory tồn tại
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def clear_gpu_cache():
    """Clear GPU cache để giải phóng memory"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info("✓ GPU cache cleared")

def check_gpu():
    """Kiểm tra và hiển thị thông tin GPU"""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        free = gpu_memory - reserved
        
        logger.info(f"✓ GPU available: {gpu_name}")
        logger.info(f"  - Total GPU Memory: {gpu_memory:.2f} GB")
        logger.info(f"  - Allocated: {allocated:.2f} GB")
        logger.info(f"  - Reserved: {reserved:.2f} GB")
        logger.info(f"  - Free: {free:.2f} GB")
        
        # Cảnh báo nếu memory thấp
        if free < 2.0:
            logger.warning(f"⚠ Low GPU memory! Only {free:.2f} GB free. Consider reducing batch size.")
        
        return True
    else:
        logger.warning("⚠ No GPU available, training will be slow")
        return False

def auto_adjust_batch_size(initial_batch_size: int, gpu_free_memory_gb: float) -> int:
    """
    Tự động điều chỉnh batch size dựa trên GPU memory
    
    Args:
        initial_batch_size: Batch size ban đầu
        gpu_free_memory_gb: GPU memory còn trống (GB)
        
    Returns:
        Batch size được đề xuất
    """
    # Ước tính memory cần cho mỗi batch (rough estimate)
    # BGE-M3 với max_length=512: ~0.1-0.2 GB per batch item
    estimated_memory_per_item = 0.15  # GB
    
    # Cần ít nhất 2GB free để training ổn định
    available_for_training = max(0, gpu_free_memory_gb - 2.0)
    
    if available_for_training <= 0:
        logger.warning("⚠ Very low GPU memory, using minimal batch size")
        return 4
    
    # Tính batch size tối đa có thể
    max_batch_size = int(available_for_training / estimated_memory_per_item)
    
    # Lấy giá trị nhỏ hơn giữa initial và max
    adjusted_batch_size = min(initial_batch_size, max_batch_size)
    
    # Đảm bảo batch size tối thiểu là 4
    adjusted_batch_size = max(4, adjusted_batch_size)
    
    if adjusted_batch_size < initial_batch_size:
        logger.info(f"💡 Auto-adjusted batch size: {initial_batch_size} -> {adjusted_batch_size}")
        logger.info(f"   (Based on available GPU memory: {gpu_free_memory_gb:.2f} GB)")
    
    return adjusted_batch_size

# ============================================
# 3. LOAD DATASET TỪ JSONL
# ============================================

def clean_text(text: str) -> str:
    """
    Làm sạch và chuẩn hóa text
    
    Args:
        text: Text cần làm sạch
        
    Returns:
        Text đã được làm sạch
    """
    if not text or not isinstance(text, str):
        return ""
    
    # Strip whitespace
    text = text.strip()
    
    # Loại bỏ whitespace thừa
    text = re.sub(r'\s+', ' ', text)
    
    return text

def load_embedding_texts(
    jsonl_path: str,
    min_length: int = MIN_TEXT_LENGTH,
    max_length: int = MAX_TEXT_LENGTH
) -> Tuple[List[Dict], Dict]:
    """
    Load và filter danh sách embedding_text từ file JSONL (bao gồm book_id)
    
    Args:
        jsonl_path: Đường dẫn đến file JSONL
        min_length: Độ dài tối thiểu (characters)
        max_length: Độ dài tối đa (characters)
        
    Returns:
        Tuple (List các dict {'book_id': int, 'embedding_text': str}, Dict thống kê)
    """
    items = []
    stats = {
        'total_lines': 0,
        'valid_texts': 0,
        'skipped_empty': 0,
        'skipped_too_short': 0,
        'skipped_too_long': 0,
        'text_lengths': []
    }
    
    logger.info(f"📖 Loading data from {jsonl_path}...")
    
    if not os.path.exists(jsonl_path):
        raise FileNotFoundError(f"File not found: {jsonl_path}")
    
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            stats['total_lines'] += 1
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                book_id = data.get("book_id")
                embedding_text = data.get("embedding_text", "")
                
                # Clean text
                embedding_text = clean_text(embedding_text)
                
                # Filter empty
                if not embedding_text:
                    stats['skipped_empty'] += 1
                    continue
                
                # Filter by length
                text_len = len(embedding_text)
                if text_len < min_length:
                    stats['skipped_too_short'] += 1
                    continue
                
                if text_len > max_length:
                    stats['skipped_too_long'] += 1
                    continue
                
                items.append({
                    'book_id': book_id,
                    'embedding_text': embedding_text
                })
                stats['valid_texts'] += 1
                stats['text_lengths'].append(text_len)
                
            except json.JSONDecodeError as e:
                logger.warning(f"⚠ Skip invalid JSON at line {line_num}: {e}")
                continue
    
    logger.info(f"✓ Loaded {len(items)} valid embedding texts")
    logger.info(f"  - Total lines processed: {stats['total_lines']}")
    logger.info(f"  - Skipped (empty): {stats['skipped_empty']}")
    logger.info(f"  - Skipped (too short <{min_length}): {stats['skipped_too_short']}")
    logger.info(f"  - Skipped (too long >{max_length}): {stats['skipped_too_long']}")
    
    return items, stats

# ============================================
# 4. THỐNG KÊ DATASET
# ============================================

def analyze_dataset(items: List[Dict], stats: Dict) -> Dict:
    """
    Phân tích và hiển thị thống kê về dataset
    
    Args:
        items: List các dict {'book_id': int, 'embedding_text': str}
        stats: Dict chứa thống kê từ load_embedding_texts
        
    Returns:
        Dict chứa thống kê chi tiết
    """
    if not items:
        return {}
    
    lengths = stats.get('text_lengths', [len(item['embedding_text']) for item in items])
    
    analysis = {
        'total_texts': len(items),
        'avg_length': np.mean(lengths),
        'median_length': np.median(lengths),
        'min_length': np.min(lengths),
        'max_length': np.max(lengths),
        'std_length': np.std(lengths),
        'percentile_95': np.percentile(lengths, 95),
        'percentile_99': np.percentile(lengths, 99)
    }
    
    logger.info("\n📊 Dataset Statistics:")
    logger.info(f"  - Total texts: {analysis['total_texts']}")
    logger.info(f"  - Average length: {analysis['avg_length']:.1f} characters")
    logger.info(f"  - Median length: {analysis['median_length']:.1f} characters")
    logger.info(f"  - Min/Max length: {analysis['min_length']}/{analysis['max_length']} characters")
    logger.info(f"  - 95th percentile: {analysis['percentile_95']:.1f} characters")
    logger.info(f"  - 99th percentile: {analysis['percentile_99']:.1f} characters")
    
    # Gợi ý max_length dựa trên percentile
    suggested_max_length = int(min(analysis['percentile_99'] * 1.2, MAX_SEQUENCE_LENGTH * 4))
    logger.info(f"\n💡 Suggested max_length: {suggested_max_length} (current: {MAX_SEQUENCE_LENGTH})")
    
    return analysis

def auto_adjust_epochs(dataset_size: int) -> int:
    """
    Tự động điều chỉnh số epochs dựa trên dataset size
    
    Args:
        dataset_size: Số lượng samples trong dataset
        
    Returns:
        Số epochs được đề xuất
    """
    if dataset_size < 1000:
        epochs = 3
    elif dataset_size < 5000:
        epochs = 2
    elif dataset_size < 10000:
        epochs = 1
    else:
        epochs = 1
    
    logger.info(f"💡 Auto-adjusted epochs: {epochs} (based on dataset size: {dataset_size})")
    return epochs

# ============================================
# 5. TẠO DATASET CHO TRAINING
# ============================================

def create_input_examples(items: List[Dict]) -> Tuple[List[InputExample], List[Dict]]:
    """
    Tạo InputExample cho sentence-transformers với Multiple Negatives Ranking Loss
    
    Với Multiple Negatives Ranking Loss:
    - Mỗi InputExample cần 2 texts: [anchor, positive]
    - Trong trường hợp unsupervised, ta coi mỗi text là cả anchor và positive
    - Loss function sẽ tự động tạo negatives từ các texts khác trong batch
    
    Args:
        items: List các dict {'book_id': int, 'embedding_text': str}
        
    Returns:
        Tuple (List các InputExample, List items để giữ book_id mapping)
    """
    examples = []
    logger.info("📝 Creating training examples...")
    
    for item in tqdm(items, desc="Creating examples"):
        text = item['embedding_text']
        # Positive pair: text với chính nó
        # Multiple Negatives Ranking Loss sẽ tự động tạo negatives từ batch
        examples.append(InputExample(texts=[text, text]))
    
    logger.info(f"✓ Created {len(examples)} training examples")
    return examples, items

# ============================================
# 6. KHỞI TẠO MODEL
# ============================================

def initialize_model(model_name: str, max_seq_length: int = 512, device: str = None):
    """
    Khởi tạo SentenceTransformer model từ BAAI/bge-m3
    
    Args:
        model_name: Tên model trên HuggingFace
        max_seq_length: Độ dài tối đa của sequence
        device: Device để load model (None = auto-detect)
        
    Returns:
        SentenceTransformer model
    """
    logger.info(f"🤖 Loading model: {model_name}...")
    
    # Auto-detect device
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model với sentence-transformers
    # Note: Warning về tokenizer regex pattern có thể xuất hiện nhưng không ảnh hưởng functionality
    # Warning đã được suppress ở đầu file
    model = SentenceTransformer(model_name, device=device)
    
    # Set max sequence length
    model.max_seq_length = max_seq_length
    
    logger.info(f"✓ Model loaded successfully")
    logger.info(f"  - Max sequence length: {max_seq_length}")
    logger.info(f"  - Model device: {next(model.parameters()).device}")
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  - Total parameters: {total_params:,}")
    logger.info(f"  - Trainable parameters: {trainable_params:,}")
    
    return model

# ============================================
# 7. SETUP TRAINING
# ============================================

def setup_training(
    model: SentenceTransformer,
    train_examples: List[InputExample],
    batch_size: int,
    epochs: int,
    learning_rate: float,
    warmup_steps_ratio: float = 0.1
):
    """
    Setup training với Multiple Negatives Ranking Loss
    
    Args:
        model: SentenceTransformer model
        train_examples: List các InputExample
        batch_size: Batch size
        epochs: Số epochs
        learning_rate: Learning rate
        warmup_steps_ratio: Tỷ lệ warmup steps
        
    Returns:
        loss function và số warmup steps
    """
    # Tính số warmup steps
    steps_per_epoch = len(train_examples) // batch_size
    if steps_per_epoch == 0:
        steps_per_epoch = 1
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_steps_ratio))
    
    logger.info("\n📊 Training Configuration:")
    logger.info(f"  - Total examples: {len(train_examples)}")
    logger.info(f"  - Batch size: {batch_size}")
    logger.info(f"  - Epochs: {epochs}")
    logger.info(f"  - Steps per epoch: {steps_per_epoch}")
    logger.info(f"  - Total steps: {total_steps}")
    logger.info(f"  - Warmup steps: {warmup_steps} ({warmup_steps_ratio*100:.1f}%)")
    logger.info(f"  - Learning rate: {learning_rate}")
    
    # Multiple Negatives Ranking Loss
    # Loss này sẽ tự động tạo negatives từ các samples khác trong batch
    # Với mỗi positive pair (text, text), các texts khác trong batch sẽ là negatives
    train_loss = losses.MultipleNegativesRankingLoss(model)
    
    logger.info("  - Loss function: MultipleNegativesRankingLoss")
    logger.info("    (Auto-generates negatives from in-batch samples)")
    
    return train_loss, warmup_steps

# ============================================
# 8. TRAIN MODEL
# ============================================

def train_model(
    model: SentenceTransformer,
    train_examples: List[InputExample],
    train_loss,
    output_dir: str,
    batch_size: int = 16,
    gradient_accumulation_steps: int = 4,
    epochs: int = 1,
    learning_rate: float = 2e-5,
    warmup_steps: int = 0,
    use_fp16: bool = True,
    auto_clear_cache: bool = True
):
    """
    Train model với các hyperparameters đã cấu hình
    
    Args:
        model: SentenceTransformer model
        train_examples: List các InputExample
        train_loss: Loss function
        output_dir: Thư mục để lưu model
        batch_size: Batch size
        gradient_accumulation_steps: Số steps để accumulate gradients
        epochs: Số epochs
        learning_rate: Learning rate
        warmup_steps: Số warmup steps
        use_fp16: Sử dụng mixed precision training
        auto_clear_cache: Tự động clear GPU cache trước khi training
    """
    logger.info("\n🚀 Starting training...")
    logger.info(f"  - Output directory: {output_dir}")
    
    # Clear GPU cache nếu cần
    if auto_clear_cache and torch.cuda.is_available():
        logger.info("  - Clearing GPU cache...")
        clear_gpu_cache()
    
    # Kiểm tra và điều chỉnh batch size tự động
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        allocated = torch.cuda.memory_allocated(0) / 1024**3
        reserved = torch.cuda.memory_reserved(0) / 1024**3
        free_memory = gpu_memory - reserved
        
        adjusted_batch_size = auto_adjust_batch_size(batch_size, free_memory)
        if adjusted_batch_size != batch_size:
            batch_size = adjusted_batch_size
            logger.info(f"  - Using adjusted batch size: {batch_size}")
    
    # Tạo output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Tính checkpoint save steps (save mỗi epoch)
    steps_per_epoch = len(train_examples) // batch_size
    if steps_per_epoch == 0:
        steps_per_epoch = 1
    checkpoint_save_steps = steps_per_epoch
    
    # Tạo DataLoader từ train_examples
    # sentence-transformers yêu cầu DataLoader object, không phải list
    if HAS_NO_DUPLICATES_LOADER:
        # NoDuplicatesDataLoader đảm bảo không có duplicate trong batch
        # Đây là cách được khuyến nghị cho Multiple Negatives Ranking Loss
        train_dataloader = NoDuplicatesDataLoader(
            train_examples,
            batch_size=batch_size
        )
        logger.info("  - Using NoDuplicatesDataLoader")
    else:
        # Fallback: Tạo DataLoader với dataset wrapper
        # sentence-transformers cần DataLoader có collate_fn
        from sentence_transformers.datasets import SentenceDataset
        
        try:
            # Thử sử dụng SentenceDataset nếu có
            train_dataset = SentenceDataset(train_examples)
            train_dataloader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True
            )
            logger.info("  - Using SentenceDataset with DataLoader")
        except (ImportError, AttributeError):
            # Fallback cuối cùng: Tạo dataset đơn giản
            # sentence-transformers sẽ tự xử lý collate trong fit()
            class SimpleDataset:
                def __init__(self, examples):
                    self.examples = examples
                
                def __len__(self):
                    return len(self.examples)
                
                def __getitem__(self, idx):
                    return self.examples[idx]
            
            train_dataset = SimpleDataset(train_examples)
            # Không set collate_fn, để sentence-transformers tự xử lý
            train_dataloader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True
            )
            logger.info("  - Using simple Dataset with DataLoader")
    
    # Đảm bảo wandb bị tắt (nếu có)
    try:
        import wandb
        wandb.init(mode="disabled")
        logger.info("  - Wandb disabled")
    except (ImportError, Exception):
        # Wandb không có hoặc đã bị tắt, không sao
        pass
    
    # Log training configuration
    logger.info(f"\n📊 Training Configuration:")
    logger.info(f"  - Batch size: {batch_size}")
    logger.info(f"  - Epochs: {epochs}")
    logger.info(f"  - Learning rate: {learning_rate}")
    logger.info(f"  - Mixed precision (FP16): {use_fp16}")
    if gradient_accumulation_steps > 1:
        logger.info(f"  - Note: Gradient accumulation ({gradient_accumulation_steps}x) not directly supported")
        logger.info(f"    Consider increasing epochs or adjusting learning rate if needed")
    
    # Train model
    try:
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            optimizer_params={'lr': learning_rate},
            output_path=output_dir,  # Lưu vào temp dir, không phải Drive
            show_progress_bar=True,
            use_amp=use_fp16,  # Mixed precision training
            checkpoint_path=output_dir,  # Lưu checkpoint
            checkpoint_save_steps=checkpoint_save_steps,  # Save mỗi epoch
            scheduler='WarmupLinear',  # Learning rate scheduler
        )
        
        logger.info("\n✓ Training completed!")
        logger.info(f"  - Model saved to: {output_dir}")
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise

# ============================================
# 9. VERIFY MODEL OUTPUT
# ============================================

def verify_model_saved(output_dir: str):
    """
    Kiểm tra các file model đã được lưu đúng chưa
    
    Args:
        output_dir: Thư mục chứa model
    """
    logger.info("\n🔍 Verifying saved model...")
    
    output_path = Path(output_dir)
    if not output_path.exists():
        logger.error(f"❌ Output directory does not exist: {output_dir}")
        return False
    
    required_files = [
        "config.json",
        "tokenizer_config.json",
    ]
    
    optional_files = [
        "vocab.txt",
        "tokenizer.json",
        "special_tokens_map.json"
    ]
    
    # Kiểm tra model file (có thể là .bin hoặc .safetensors)
    model_files = list(output_path.glob("*.bin")) + \
                  list(output_path.glob("*.safetensors")) + \
                  list(output_path.glob("pytorch_model.bin")) + \
                  list(output_path.glob("model.safetensors"))
    
    all_good = True
    
    if model_files:
        model_file = model_files[0]
        file_size_mb = model_file.stat().st_size / (1024 * 1024)
        logger.info(f"✓ Model file found: {model_file.name} ({file_size_mb:.2f} MB)")
    else:
        logger.warning("⚠ Warning: Model file not found")
        all_good = False
    
    # Kiểm tra các file config bắt buộc
    for file in required_files:
        file_path = output_path / file
        if file_path.exists():
            logger.info(f"✓ {file} exists")
        else:
            logger.warning(f"⚠ {file} not found")
            all_good = False
    
    # Kiểm tra các file optional
    for file in optional_files:
        file_path = output_path / file
        if file_path.exists():
            logger.info(f"✓ {file} exists")
    
    if all_good:
        logger.info("\n✓ Verification completed - All required files present")
    else:
        logger.warning("\n⚠ Verification completed - Some files missing")
    
    return all_good

def generate_and_save_embeddings(
    model: SentenceTransformer,
    items: List[Dict],
    embeddings_file: str,
    mapping_file: str,
    batch_size: int = 32
):
    """
    Generate embeddings cho tất cả books và lưu vào file nhẹ
    
    Args:
        model: SentenceTransformer model đã được train
        items: List các dict {'book_id': int, 'embedding_text': str}
        embeddings_file: Đường dẫn file để lưu embeddings (parquet)
        mapping_file: Đường dẫn file để lưu mapping book_id (json)
        batch_size: Batch size cho encoding
    """
    logger.info("\n📊 Generating embeddings for all books...")
    
    # Extract texts và book_ids
    texts = [item['embedding_text'] for item in items]
    book_ids = [item['book_id'] for item in items]
    
    logger.info(f"  - Total books: {len(texts)}")
    logger.info(f"  - Batch size: {batch_size}")
    
    # Generate embeddings
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch_texts = texts[i:i+batch_size]
        batch_embeddings = model.encode(
            batch_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size
        )
        embeddings.extend(batch_embeddings)
    
    logger.info(f"✓ Generated {len(embeddings)} embeddings")
    logger.info(f"  - Embedding dimension: {len(embeddings[0])}")
    
    # Lưu embeddings vào parquet
    try:
        import pandas as pd
        df = pd.DataFrame({
            'book_id': book_ids,
            'embedding': [emb.tolist() for emb in embeddings]
        })
        
        os.makedirs(os.path.dirname(embeddings_file), exist_ok=True)
        df.to_parquet(embeddings_file, index=False, compression='snappy')
        logger.info(f"✓ Saved embeddings to {embeddings_file}")
        logger.info(f"  - File size: {os.path.getsize(embeddings_file) / (1024**2):.2f} MB")
    except ImportError:
        # Fallback: Lưu dưới dạng numpy
        logger.warning("⚠ pandas not available, saving as numpy file")
        np.savez_compressed(
            embeddings_file.replace('.parquet', '.npz'),
            book_ids=np.array(book_ids),
            embeddings=np.array(embeddings)
        )
    
    # Lưu mapping book_id (index -> book_id)
    mapping = {i: book_id for i, book_id in enumerate(book_ids)}
    os.makedirs(os.path.dirname(mapping_file), exist_ok=True)
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    logger.info(f"✓ Saved mapping to {mapping_file}")
    
    return embeddings, mapping

def test_model_loading(output_dir: str):
    """
    Test load lại model để đảm bảo model có thể sử dụng được
    
    Args:
        output_dir: Thư mục chứa model
    """
    logger.info("\n🧪 Testing model loading...")
    
    try:
        # Load model từ output directory
        # Warning về tokenizer regex pattern đã được suppress ở đầu file
        test_model = SentenceTransformer(output_dir)
        
        # Test encode một sample text
        test_text = "Cuốn sách về khoa học và công nghệ."
        embedding = test_model.encode(test_text, normalize_embeddings=True)
        
        logger.info(f"✓ Model loaded successfully")
        logger.info(f"  - Embedding dimension: {len(embedding)}")
        logger.info(f"  - Embedding norm: {np.linalg.norm(embedding):.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Model loading test failed: {e}")
        return False

# ============================================
# 9. MAIN EXECUTION
# ============================================

def main():
    """Main function để chạy toàn bộ pipeline"""
    
    logger.info("=" * 60)
    logger.info("Fine-tuning BAAI/bge-m3 for Vietnamese Book Data")
    logger.info("=" * 60)
    
    try:
        # 1. Check GPU
        check_gpu()
        
        # 2. Mount Google Drive
        mount_google_drive()
        
        # 3. Load và filter dataset
        items, load_stats = load_embedding_texts(
            INPUT_JSONL,
            min_length=MIN_TEXT_LENGTH,
            max_length=MAX_TEXT_LENGTH
        )
        
        if len(items) == 0:
            raise ValueError("No valid texts found in input file after filtering!")
        
        # 4. Phân tích dataset
        dataset_analysis = analyze_dataset(items, load_stats)
        
        # 5. Tự động điều chỉnh epochs nếu cần
        final_epochs = EPOCHS
        if EPOCHS == 1:  # Chỉ auto-adjust nếu epochs = 1 (default)
            final_epochs = auto_adjust_epochs(len(items))
        
        # 6. Tạo InputExamples (giữ items để sau này generate embeddings)
        train_examples, items_for_embeddings = create_input_examples(items)
        
        # 7. Khởi tạo model
        model = initialize_model(MODEL_NAME, MAX_SEQUENCE_LENGTH)
        
        # 8. Setup training
        train_loss, warmup_steps = setup_training(
            model=model,
            train_examples=train_examples,
            batch_size=BATCH_SIZE,
            epochs=final_epochs,
            learning_rate=LEARNING_RATE,
            warmup_steps_ratio=WARMUP_STEPS_RATIO
        )
        
        # 9. Train model (lưu vào temp dir, không lưu vào Drive)
        train_model(
            model=model,
            train_examples=train_examples,
            train_loss=train_loss,
            output_dir=TEMP_MODEL_DIR,  # Lưu tạm thời
            batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            epochs=final_epochs,
            learning_rate=LEARNING_RATE,
            warmup_steps=warmup_steps,
            use_fp16=USE_FP16,
            auto_clear_cache=AUTO_CLEAR_CACHE
        )
        
        # 10. Generate embeddings và lưu vào Drive (chỉ embeddings + mapping)
        logger.info("\n" + "=" * 60)
        logger.info("Generating and saving embeddings...")
        logger.info("=" * 60)
        generate_and_save_embeddings(
            model=model,
            items=items_for_embeddings,
            embeddings_file=EMBEDDINGS_FILE,
            mapping_file=MAPPING_FILE,
            batch_size=BATCH_SIZE
        )
        
        # 11. Cleanup: Xóa model tạm thời (không cần nữa)
        logger.info(f"\n🧹 Cleaning up temporary model files...")
        try:
            import shutil
            if os.path.exists(TEMP_MODEL_DIR):
                shutil.rmtree(TEMP_MODEL_DIR)
                logger.info(f"✓ Removed temporary model directory: {TEMP_MODEL_DIR}")
        except Exception as e:
            logger.warning(f"⚠ Could not remove temp model: {e}")
        
        logger.info("\n" + "=" * 60)
        logger.info("✅ Fine-tuning completed successfully!")
        logger.info("=" * 60)
        logger.info(f"\n📦 Output files saved to Google Drive:")
        logger.info(f"  - Embeddings: {EMBEDDINGS_FILE}")
        logger.info(f"  - Mapping: {MAPPING_FILE}")
        logger.info("\n📋 Next steps:")
        logger.info("  1. Download embeddings file from Google Drive")
        logger.info("  2. Load embeddings và mapping vào Qdrant")
        logger.info("  3. Example usage:")
        logger.info("     import pandas as pd")
        logger.info(f"     df = pd.read_parquet('{EMBEDDINGS_FILE}')")
        logger.info("     # df contains 'book_id' and 'embedding' columns")
        
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()

