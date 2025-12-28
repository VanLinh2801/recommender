"""
Vector search với hỗ trợ cả Qdrant và FAISS (file-based)
Tự động chọn phương thức dựa trên availability
"""
import os
from typing import List, Dict, Optional, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)

# Try to import Qdrant
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    QdrantClient = None

# Try to import FAISS
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    faiss = None

# Try to import SentenceTransformer
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMER_AVAILABLE = False
    SentenceTransformer = None


class VectorSearch:
    """
    Unified vector search class hỗ trợ cả Qdrant và FAISS
    """
    
    def __init__(
        self,
        embeddings_file: Optional[str] = None,
        use_qdrant: Optional[bool] = None,
        qdrant_url: Optional[str] = None,
        qdrant_api_key: Optional[str] = None,
        collection_name: str = "books"
    ):
        """
        Khởi tạo VectorSearch
        
        Args:
            embeddings_file: Đường dẫn đến file embeddings parquet
            use_qdrant: True = dùng Qdrant, False = dùng FAISS, None = auto-detect
            qdrant_url: Qdrant Cloud URL (nếu dùng Qdrant Cloud)
            qdrant_api_key: Qdrant Cloud API key
            collection_name: Tên collection
        """
        self.collection_name = collection_name
        self.embeddings_file = embeddings_file
        self.use_qdrant = use_qdrant
        self.qdrant_client = None
        self.faiss_index = None
        self.embeddings_data = None
        self.book_ids = None
        
        # Auto-detect method
        if use_qdrant is None:
            # Try Qdrant first if available
            if QDRANT_AVAILABLE:
                try:
                    if qdrant_url:
                        # Qdrant Cloud
                        self.qdrant_client = QdrantClient(
                            url=qdrant_url,
                            api_key=qdrant_api_key
                        )
                    else:
                        # Local Qdrant
                        qdrant_host = os.getenv("QDRANT_HOST", "localhost")
                        qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
                        self.qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
                    
                    # Test connection
                    self.qdrant_client.get_collection(collection_name)
                    self.use_qdrant = True
                    logger.info("Using Qdrant for vector search")
                except Exception as e:
                    logger.warning(f"Qdrant not available: {e}. Falling back to FAISS.")
                    self.use_qdrant = False
            else:
                self.use_qdrant = False
        
        # Initialize based on method
        if self.use_qdrant:
            self._init_qdrant()
        else:
            self._init_faiss()
    
    def _init_qdrant(self):
        """Initialize Qdrant search"""
        if self.qdrant_client is None:
            raise ValueError("Qdrant client not initialized")
        logger.info("Vector search initialized with Qdrant")
    
    def _init_faiss(self):
        """Initialize FAISS search from file"""
        if not FAISS_AVAILABLE:
            raise ImportError(
                "FAISS not available. Install with: pip install faiss-cpu"
            )
        
        if self.embeddings_file is None:
            # Try default path
            from pathlib import Path
            default_path = Path("recommend/embedding/book_embeddings.parquet")
            if default_path.exists():
                self.embeddings_file = str(default_path)
            else:
                raise FileNotFoundError(
                    "Embeddings file not found. Please specify embeddings_file path."
                )
        
        # Load embeddings
        logger.info(f"Loading embeddings from {self.embeddings_file}...")
        try:
            import polars as pl
            df = pl.read_parquet(self.embeddings_file)
        except ImportError:
            import pandas as pd
            df = pd.read_parquet(self.embeddings_file)
        
        # Extract embeddings and book_ids
        embeddings_list = []
        book_ids_list = []
        
        for row in df.iter_rows(named=True):
            embedding = row['embedding']
            book_id = row['book_id']
            
            if isinstance(embedding, list):
                embedding = np.array(embedding, dtype=np.float32)
            elif isinstance(embedding, np.ndarray):
                embedding = embedding.astype(np.float32)
            
            embeddings_list.append(embedding)
            book_ids_list.append(int(book_id))
        
        # Create FAISS index
        dimension = len(embeddings_list[0])
        self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        embeddings_array = np.vstack(embeddings_list).astype(np.float32)
        faiss.normalize_L2(embeddings_array)
        
        self.faiss_index.add(embeddings_array)
        self.book_ids = np.array(book_ids_list)
        self.embeddings_data = embeddings_array
        
        logger.info(f"FAISS index created with {len(book_ids_list)} vectors")
    
    def search(
        self,
        query: Union[str, np.ndarray, List[float]],
        top_k: int = 10,
        score_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Search vectors
        
        Args:
            query: Query text hoặc embedding vector
            top_k: Số lượng kết quả
            score_threshold: Ngưỡng score tối thiểu
            
        Returns:
            List các dict {'book_id': int, 'score': float}
        """
        if self.use_qdrant:
            return self._search_qdrant(query, top_k, score_threshold)
        else:
            return self._search_faiss(query, top_k, score_threshold)
    
    def _search_qdrant(
        self,
        query: Union[str, np.ndarray, List[float]],
        top_k: int,
        score_threshold: Optional[float]
    ) -> List[Dict]:
        """Search using Qdrant"""
        from .qdrant.search import BookSearch
        
        searcher = BookSearch(
            qdrant_client=self.qdrant_client,
            collection_name=self.collection_name
        )
        return searcher.search(query, top_k=top_k, score_threshold=score_threshold)
    
    def _search_faiss(
        self,
        query: Union[str, np.ndarray, List[float]],
        top_k: int,
        score_threshold: Optional[float]
    ) -> List[Dict]:
        """Search using FAISS"""
        # Encode query if it's text
        if isinstance(query, str):
            if not SENTENCE_TRANSFORMER_AVAILABLE:
                raise ImportError(
                    "SentenceTransformer not available for text encoding. "
                    "Please provide embedding vector instead."
                )
            # Load model
            model = SentenceTransformer("BAAI/bge-m3")
            query_vector = model.encode(query, normalize_embeddings=True)
        elif isinstance(query, list):
            query_vector = np.array(query, dtype=np.float32)
        else:
            query_vector = query.astype(np.float32) if isinstance(query, np.ndarray) else query
        
        # Normalize for cosine similarity
        query_vector = query_vector.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_vector)
        
        # Search
        scores, indices = self.faiss_index.search(query_vector, top_k)
        
        # Format results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty results
                continue
            if score_threshold and score < score_threshold:
                continue
            
            results.append({
                'book_id': int(self.book_ids[idx]),
                'score': float(score),
                'payload': {}
            })
        
        return results
    
    def search_by_book_id(
        self,
        book_id: int,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Tìm sách tương tự dựa trên book_id
        
        Args:
            book_id: ID của sách
            top_k: Số lượng kết quả
            
        Returns:
            List các dict {'book_id': int, 'score': float}
        """
        if self.use_qdrant:
            from .qdrant.search import BookSearch
            searcher = BookSearch(
                qdrant_client=self.qdrant_client,
                collection_name=self.collection_name
            )
            return searcher.search_by_book_id(book_id, top_k=top_k)
        else:
            # Find book_id in FAISS index
            book_idx = np.where(self.book_ids == book_id)[0]
            if len(book_idx) == 0:
                logger.warning(f"Book ID {book_id} not found")
                return []
            
            # Get embedding
            query_vector = self.embeddings_data[book_idx[0]:book_idx[0]+1]
            
            # Search
            return self._search_faiss(query_vector, top_k=top_k + 1, score_threshold=None)


def get_vector_search(
    use_qdrant: Optional[bool] = None,
    embeddings_file: Optional[str] = None
) -> VectorSearch:
    """
    Factory function để tạo VectorSearch instance
    
    Args:
        use_qdrant: True = Qdrant, False = FAISS, None = auto
        embeddings_file: Đường dẫn đến embeddings file
        
    Returns:
        VectorSearch instance
    """
    # Check for Qdrant Cloud config
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    
    return VectorSearch(
        embeddings_file=embeddings_file,
        use_qdrant=use_qdrant,
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key
    )

