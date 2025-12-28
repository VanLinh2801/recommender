"""
Search utilities cho Qdrant - semantic search với embeddings
"""

import os
from typing import List, Dict, Optional, Union, TYPE_CHECKING
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import logging

# Lazy import SentenceTransformer để tránh lỗi PyTorch DLL khi không cần
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
else:
    SentenceTransformer = None

logger = logging.getLogger(__name__)

# Default config
# Hỗ trợ cả Qdrant Cloud (qua URL) và local Qdrant
QDRANT_URL = os.getenv("QDRANT_URL")  # Qdrant Cloud URL
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")  # Qdrant Cloud API key
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "books"
MODEL_NAME = "BAAI/bge-m3"  # Hoặc đường dẫn đến model đã fine-tune


class BookSearch:
    """
    Class để thực hiện semantic search trên Qdrant
    """
    
    def __init__(
        self,
        qdrant_client: Optional[QdrantClient] = None,
        model: Optional[SentenceTransformer] = None,
        collection_name: str = COLLECTION_NAME,
        model_path: Optional[str] = None
    ):
        """
        Khởi tạo BookSearch
        
        Args:
            qdrant_client: QdrantClient instance (None = tạo mới)
            model: SentenceTransformer model (None = load từ model_path hoặc MODEL_NAME)
            collection_name: Tên collection trong Qdrant
            model_path: Đường dẫn đến model đã fine-tune (None = dùng MODEL_NAME)
        """
        # Qdrant client
        if qdrant_client is None:
            # Ưu tiên Qdrant Cloud nếu có URL
            if QDRANT_URL:
                self.qdrant = QdrantClient(
                    url=QDRANT_URL,
                    api_key=QDRANT_API_KEY
                )
            else:
                # Fallback về local Qdrant
                self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        else:
            self.qdrant = qdrant_client
        
        self.collection_name = collection_name
        
        # Lazy load model - chỉ load khi cần
        self._model = model
        self._model_path = model_path
        self._model_loaded = model is not None
    
    @property
    def model(self):
        """Lazy load model khi cần"""
        if not self._model_loaded:
            # Lazy import SentenceTransformer
            try:
                # Import khi cần, không cần global
                from sentence_transformers import SentenceTransformer as ST
            except Exception as e:
                logger.error(f"❌ Error importing SentenceTransformer: {e}")
                raise ImportError(
                    "SentenceTransformer not available. "
                    "This may be due to PyTorch DLL issues. "
                    "Try using search with pre-computed vectors instead."
                ) from e
            
            model_to_load = self._model_path if self._model_path else MODEL_NAME
            logger.info(f"Loading model: {model_to_load}...")
            try:
                self._model = ST(model_to_load)
                logger.info("✓ Model loaded")
            except Exception as e:
                logger.error(f"❌ Error loading model: {e}")
                raise
            self._model_loaded = True
        return self._model
    
    def encode_query(self, query_text: str) -> List[float]:
        """
        Encode query text thành embedding vector
        
        Args:
            query_text: Text query
            
        Returns:
            Embedding vector (normalized)
        """
        embedding = self.model.encode(
            query_text,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embedding.tolist()
    
    def search(
        self,
        query: Union[str, List[float]],
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[Filter] = None
    ) -> List[Dict]:
        """
        Tìm kiếm semantic search trên Qdrant
        
        Args:
            query: Query text hoặc embedding vector
            top_k: Số lượng kết quả trả về
            score_threshold: Ngưỡng score tối thiểu (None = không filter)
            filter_condition: Filter condition cho Qdrant (None = không filter)
            
        Returns:
            List các dict chứa book_id, score, và payload
        """
        # Encode query nếu là text
        if isinstance(query, str):
            query_vector = self.encode_query(query)
        else:
            query_vector = query
        
        # Search trên Qdrant
        search_results = self.qdrant.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=filter_condition
        )
        
        # Format kết quả
        results = []
        for result in search_results:
            # Lấy book_id từ payload thay vì từ point ID để tránh mismatch
            book_id = result.payload.get('book_id') if result.payload else result.id
            results.append({
                'book_id': book_id,
                'score': result.score,
                'payload': result.payload
            })
        
        return results
    
    def search_by_book_id(
        self,
        book_id: int,
        top_k: int = 10,
        score_threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        Tìm kiếm sách tương tự dựa trên book_id
        
        Args:
            book_id: ID của sách (book_id thực tế, không phải point ID)
            top_k: Số lượng kết quả trả về
            score_threshold: Ngưỡng score tối thiểu
            
        Returns:
            List các dict chứa book_id, score, và payload
        """
        # Tìm point có book_id trong payload
        # Scroll qua collection để tìm book_id
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        
        scroll_result = self.qdrant.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="book_id",
                        match=MatchValue(value=book_id)
                    )
                ]
            ),
            limit=1,
            with_vectors=True
        )
        
        points = scroll_result[0]
        
        if not points:
            logger.warning(f"Book ID {book_id} not found in Qdrant")
            return []
        
        # Lấy vector của book
        book_vector = points[0].vector
        
        # Search tương tự
        return self.search(
            query=book_vector,
            top_k=top_k + 1,  # +1 vì sẽ có chính book đó
            score_threshold=score_threshold
        )
    
    def batch_search(
        self,
        queries: List[str],
        top_k: int = 10,
        score_threshold: Optional[float] = None
    ) -> List[List[Dict]]:
        """
        Batch search cho nhiều queries
        
        Args:
            queries: List các query texts
            top_k: Số lượng kết quả cho mỗi query
            score_threshold: Ngưỡng score tối thiểu
            
        Returns:
            List các list kết quả (mỗi list tương ứng với một query)
        """
        # Encode tất cả queries - handle PyTorch DLL errors
        try:
            query_vectors = self.model.encode(
                queries,
                normalize_embeddings=True,
                show_progress_bar=True,
                batch_size=32
            )
        except ImportError as e:
            logger.error(f"❌ Cannot encode queries: {e}")
            raise ImportError(
                "Model not available for encoding. "
                "This may be due to PyTorch DLL issues. "
                "Try using batch_search_with_vectors() with pre-encoded vectors instead."
            ) from e
        
        # Batch search
        all_results = []
        for query_vector in query_vectors:
            results = self.search(
                query=query_vector.tolist(),
                top_k=top_k,
                score_threshold=score_threshold
            )
            all_results.append(results)
        
        return all_results
    
    def batch_search_with_vectors(
        self,
        query_vectors: List[List[float]],
        top_k: int = 10,
        score_threshold: Optional[float] = None
    ) -> List[List[Dict]]:
        """
        Batch search với pre-encoded vectors (không cần model)
        
        Args:
            query_vectors: List các embedding vectors đã được encode sẵn
            top_k: Số lượng kết quả cho mỗi query
            score_threshold: Ngưỡng score tối thiểu
            
        Returns:
            List các list kết quả (mỗi list tương ứng với một query)
        """
        all_results = []
        for query_vector in query_vectors:
            results = self.search(
                query=query_vector,
                top_k=top_k,
                score_threshold=score_threshold
            )
            all_results.append(results)
        
        return all_results
    
    def get_collection_info(self) -> Dict:
        """
        Lấy thông tin về collection
        
        Returns:
            Dict chứa thông tin collection
        """
        try:
            collection_info = self.qdrant.get_collection(self.collection_name)
            return {
                'name': self.collection_name,
                'points_count': collection_info.points_count,
                'vector_size': collection_info.config.params.vectors.size,
                'distance': collection_info.config.params.vectors.distance.value
            }
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            return {}


def get_qdrant_client(
    host: Optional[str] = None,
    port: Optional[int] = None,
    url: Optional[str] = None,
    api_key: Optional[str] = None
) -> QdrantClient:
    """
    Tạo Qdrant client (hỗ trợ cả Cloud và local)
    
    Args:
        host: Qdrant host (local)
        port: Qdrant port (local)
        url: Qdrant Cloud URL
        api_key: Qdrant Cloud API key
        
    Returns:
        QdrantClient instance
    """
    # Ưu tiên Qdrant Cloud
    if url:
        return QdrantClient(url=url, api_key=api_key)
    
    # Fallback về local
    host = host or QDRANT_HOST
    port = port or QDRANT_PORT
    return QdrantClient(host=host, port=port)


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Tạo BookSearch instance
    searcher = BookSearch()
    
    # Test search
    query = "sách về khoa học và công nghệ"
    logger.info(f"\n🔍 Searching for: '{query}'")
    
    results = searcher.search(query, top_k=5)
    
    logger.info(f"\n📚 Found {len(results)} results:")
    for i, result in enumerate(results, 1):
        logger.info(f"  {i}. Book ID: {result['book_id']}, Score: {result['score']:.4f}")

