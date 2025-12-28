"""
Script để upload embeddings lên Qdrant Cloud
Sử dụng khi deploy lên Streamlit Cloud
"""
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from recommend.qdrant.load_embeddings import (
    load_embeddings, upsert_embeddings, initialize_collection
)
from qdrant_client import QdrantClient
from pathlib import Path
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

def main():
    """Upload embeddings to Qdrant Cloud"""
    
    # Get config from environment
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    
    if not qdrant_url:
        logger.error("QDRANT_URL not set. Please set it in environment variables.")
        sys.exit(1)
    
    if not qdrant_api_key:
        logger.error("QDRANT_API_KEY not set. Please set it in environment variables.")
        sys.exit(1)
    
    logger.info(f"Connecting to Qdrant Cloud: {qdrant_url}")
    
    # Test connection
    try:
        client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        collections = client.get_collections()
        logger.info(f"Connected successfully. Found {len(collections.collections)} collections.")
    except Exception as e:
        logger.error(f"Failed to connect to Qdrant Cloud: {e}")
        sys.exit(1)
    
    # Upload embeddings
    logger.info("Starting upload...")
    try:
        # Load embeddings
        base_dir = Path(__file__).parent.parent
        embeddings_file = base_dir / "recommend" / "embedding" / "book_embeddings.parquet"
        mapping_file = base_dir / "recommend" / "qdrant" / "embedding" / "book_id_mapping.json"
        
        if not embeddings_file.exists():
            logger.error(f"Embeddings file not found: {embeddings_file}")
            sys.exit(1)
        
        embeddings_data, mapping = load_embeddings(embeddings_file, mapping_file)
        
        # Get vector size
        vector_size = len(embeddings_data[0]['embedding'])
        logger.info(f"Embedding dimension: {vector_size}")
        
        # Initialize collection
        initialize_collection(client, "books", vector_size)
        
        # Upsert embeddings
        upsert_embeddings(client, "books", embeddings_data, batch_size=100)
        
        logger.info("✅ Upload completed successfully!")
    except Exception as e:
        logger.error(f"❌ Upload failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

