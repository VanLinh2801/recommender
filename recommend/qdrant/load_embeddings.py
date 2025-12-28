"""
Load embeddings từ parquet file và upsert vào Qdrant
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import logging

logger = logging.getLogger(__name__)

# Default paths
BASE_DIR = Path(__file__).parent
# Sử dụng file mới nhất từ recommend/embedding thay vì recommend/qdrant/embedding
EMBEDDINGS_FILE = BASE_DIR.parent.parent / "recommend" / "embedding" / "book_embeddings.parquet"
# Fallback về file cũ nếu file mới không tồn tại
if not EMBEDDINGS_FILE.exists():
    EMBEDDINGS_FILE = BASE_DIR / "embedding" / "book_embeddings.parquet"
MAPPING_FILE = BASE_DIR / "embedding" / "book_id_mapping.json"

# Qdrant config
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "books"


def get_qdrant_client(host: str = QDRANT_HOST, port: int = QDRANT_PORT) -> QdrantClient:
    """
    Tạo Qdrant client
    
    Args:
        host: Qdrant host
        port: Qdrant port
        
    Returns:
        QdrantClient instance
    """
    return QdrantClient(host=host, port=port)


def get_embedding_dimension(embeddings_file: Path) -> int:
    """
    Lấy dimension của embeddings từ file
    
    Args:
        embeddings_file: Đường dẫn đến file embeddings
        
    Returns:
        Embedding dimension
    """
    try:
        df = pd.read_parquet(embeddings_file, nrows=1)
        if 'embedding' in df.columns:
            embedding = df['embedding'].iloc[0]
            if isinstance(embedding, list):
                return len(embedding)
            elif isinstance(embedding, np.ndarray):
                return embedding.shape[0]
    except Exception as e:
        logger.error(f"Error getting embedding dimension: {e}")
    
    # Default cho BGE-M3
    return 1024


def initialize_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    distance: Distance = Distance.COSINE
):
    """
    Khởi tạo Qdrant collection nếu chưa tồn tại
    
    Args:
        client: QdrantClient
        collection_name: Tên collection
        vector_size: Kích thước vector
        distance: Distance metric (COSINE, EUCLID, DOT)
    """
    try:
        # Kiểm tra collection đã tồn tại chưa
        try:
            collection_info = client.get_collection(collection_name)
            logger.info(f"✓ Collection '{collection_name}' already exists")
            logger.info(f"  - Vector size: {collection_info.config.params.vectors.size}")
            logger.info(f"  - Distance: {collection_info.config.params.vectors.distance}")
            
            # Kiểm tra vector size có khớp không
            if collection_info.config.params.vectors.size != vector_size:
                logger.warning(
                    f"⚠ Vector size mismatch! "
                    f"Collection has {collection_info.config.params.vectors.size}, "
                    f"but embeddings have {vector_size}"
                )
                raise ValueError("Vector size mismatch")
        except Exception as get_error:
            # Handle version compatibility issues với qdrant-client
            error_str = str(get_error)
            if "validation error" in error_str.lower() or "pydantic" in error_str.lower():
                # Version compatibility issue - collection có thể đã tồn tại
                logger.warning(f"⚠ Version compatibility issue when checking collection")
                logger.info(f"  Attempting to create collection (will fail silently if exists)...")
                try:
                    client.create_collection(
                        collection_name=collection_name,
                        vectors_config=VectorParams(
                            size=vector_size,
                            distance=distance
                        )
                    )
                    logger.info(f"✓ Collection '{collection_name}' created successfully")
                except Exception as create_error:
                    # Collection đã tồn tại hoặc lỗi khác
                    if "already exists" in str(create_error).lower():
                        logger.info(f"✓ Collection '{collection_name}' already exists (could not verify due to version issue)")
                    else:
                        # Re-raise nếu là lỗi khác
                        raise create_error
            else:
                # Collection chưa tồn tại, tạo mới
                raise get_error
        
    except (ValueError, Exception) as e:
        # Chỉ tạo mới nếu chưa xử lý ở trên
        error_str = str(e)
        if "vector size mismatch" in error_str.lower() or "already exists" in error_str.lower():
            # Đã xử lý ở trên
            return
        
        # Collection chưa tồn tại, tạo mới
        logger.info(f"Creating collection '{collection_name}' with vector size {vector_size}...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=distance
            )
        )
        logger.info(f"✓ Collection '{collection_name}' created successfully")


def load_embeddings(embeddings_file: Path, mapping_file: Path) -> tuple[List[Dict], Dict]:
    """
    Load embeddings và mapping từ file
    
    Args:
        embeddings_file: Đường dẫn đến file parquet chứa embeddings
        mapping_file: Đường dẫn đến file json chứa mapping
        
    Returns:
        Tuple (List embeddings với book_id, Dict mapping)
    """
    logger.info(f"📖 Loading embeddings from {embeddings_file}...")
    
    if not embeddings_file.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")
    
    # Load embeddings
    df = pd.read_parquet(embeddings_file)
    logger.info(f"✓ Loaded {len(df)} embeddings")
    
    # Load mapping
    mapping = {}
    if mapping_file.exists():
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        logger.info(f"✓ Loaded mapping with {len(mapping)} entries")
    
    # Convert embeddings to list of dicts
    embeddings_data = []
    for idx, row in df.iterrows():
        embedding = row['embedding']
        book_id = row['book_id']
        
        # Convert embedding to numpy array nếu cần
        if isinstance(embedding, list):
            embedding = np.array(embedding, dtype=np.float32)
        elif isinstance(embedding, np.ndarray):
            embedding = embedding.astype(np.float32)
        
        embeddings_data.append({
            'book_id': int(book_id),
            'embedding': embedding.tolist() if isinstance(embedding, np.ndarray) else embedding
        })
    
    return embeddings_data, mapping


def upsert_embeddings(
    client: QdrantClient,
    collection_name: str,
    embeddings_data: List[Dict],
    batch_size: int = 100
):
    """
    Upsert embeddings vào Qdrant
    
    Args:
        client: QdrantClient
        collection_name: Tên collection
        embeddings_data: List các dict {'book_id': int, 'embedding': List[float]}
        batch_size: Batch size cho upsert
    """
    logger.info(f"📤 Upserting {len(embeddings_data)} embeddings to Qdrant...")
    
    points = []
    for idx, item in enumerate(embeddings_data):
        # Sử dụng index (0, 1, 2, ...) làm point ID để đảm bảo liên tục
        # Lưu book_id thực tế trong payload để tránh mismatch
        point = PointStruct(
            id=idx,  # Sử dụng index làm point ID (bắt đầu từ 0)
            vector=item['embedding'],
            payload={
                'book_id': item['book_id']  # Lưu book_id thực tế trong payload
            }
        )
        points.append(point)
        
        # Upsert theo batch
        if len(points) >= batch_size:
            client.upsert(
                collection_name=collection_name,
                points=points
            )
            logger.info(f"  - Upserted {len(points)} points...")
            points = []
    
    # Upsert phần còn lại
    if points:
        client.upsert(
            collection_name=collection_name,
            points=points
        )
        logger.info(f"  - Upserted {len(points)} points...")
    
    logger.info(f"✓ Successfully upserted all embeddings")


def load_and_upsert_embeddings(
    embeddings_file: Optional[Path] = None,
    mapping_file: Optional[Path] = None,
    qdrant_host: str = QDRANT_HOST,
    qdrant_port: int = QDRANT_PORT,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 100,
    recreate_collection: bool = False
):
    """
    Load embeddings từ file và upsert vào Qdrant
    
    Args:
        embeddings_file: Đường dẫn đến file embeddings (None = dùng default)
        mapping_file: Đường dẫn đến file mapping (None = dùng default)
        qdrant_host: Qdrant host
        qdrant_port: Qdrant port
        collection_name: Tên collection
        batch_size: Batch size cho upsert
        recreate_collection: Có xóa và tạo lại collection không
    """
    # Sử dụng default paths nếu không chỉ định
    if embeddings_file is None:
        embeddings_file = EMBEDDINGS_FILE
    if mapping_file is None:
        mapping_file = MAPPING_FILE
    
    # Tạo Qdrant client
    client = get_qdrant_client(host=qdrant_host, port=qdrant_port)
    
    # Load embeddings
    embeddings_data, mapping = load_embeddings(embeddings_file, mapping_file)
    
    # Lấy embedding dimension
    vector_size = len(embeddings_data[0]['embedding'])
    logger.info(f"  - Embedding dimension: {vector_size}")
    
    # Xóa collection cũ nếu cần
    if recreate_collection:
        try:
            client.delete_collection(collection_name)
            logger.info(f"✓ Deleted existing collection '{collection_name}'")
        except Exception:
            pass
    
    # Khởi tạo collection
    initialize_collection(client, collection_name, vector_size)
    
    # Upsert embeddings
    upsert_embeddings(client, collection_name, embeddings_data, batch_size)
    
    # Kiểm tra kết quả (handle version compatibility issues)
    try:
        collection_info = client.get_collection(collection_name)
        logger.info(f"\n✓ Collection info:")
        logger.info(f"  - Total points: {collection_info.points_count}")
        logger.info(f"  - Vector size: {collection_info.config.params.vectors.size}")
        logger.info(f"  - Distance: {collection_info.config.params.vectors.distance}")
    except Exception as e:
        # Handle version compatibility issues
        logger.warning(f"⚠ Could not get collection info (version compatibility): {e}")
        logger.info(f"\n✓ Embeddings upserted successfully")
        logger.info(f"  - Collection: {collection_name}")
        logger.info(f"  - Total embeddings: {len(embeddings_data)}")
        logger.info(f"  - Vector size: {vector_size}")


if __name__ == "__main__":
    import sys
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Parse arguments
    recreate = "--recreate" in sys.argv
    
    try:
        load_and_upsert_embeddings(recreate_collection=recreate)
        logger.info("\n✅ Successfully loaded embeddings into Qdrant!")
    except Exception as e:
        logger.error(f"\n❌ Error: {e}", exc_info=True)
        sys.exit(1)

