"""
Search utilities cho Qdrant - image search với CLIP embeddings
Tương tự search.py nhưng cho image embeddings
"""

import os
from typing import List, Dict, Optional, Union, TYPE_CHECKING
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
import logging
from pathlib import Path
from PIL import Image
import requests
from io import BytesIO

# Lazy import CLIP để tránh lỗi khi không cần
if TYPE_CHECKING:
    from transformers import CLIPModel, CLIPProcessor
else:
    CLIPModel = None
    CLIPProcessor = None

logger = logging.getLogger(__name__)

# Default config
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "books_images"
MODEL_NAME = "openai/clip-vit-base-patch32"


class ImageSearch:
    """
    Class để thực hiện image search trên Qdrant
    """
    
    def __init__(
        self,
        qdrant_client: Optional[QdrantClient] = None,
        model: Optional[CLIPModel] = None,
        processor: Optional[CLIPProcessor] = None,
        collection_name: str = COLLECTION_NAME,
        model_path: Optional[str] = None
    ):
        """
        Khởi tạo ImageSearch
        
        Args:
            qdrant_client: QdrantClient instance (None = tạo mới)
            model: CLIPModel instance (None = load từ model_path hoặc MODEL_NAME)
            processor: CLIPProcessor instance (None = load từ model_path hoặc MODEL_NAME)
            collection_name: Tên collection trong Qdrant
            model_path: Đường dẫn đến model (None = dùng MODEL_NAME)
        """
        # Qdrant client
        if qdrant_client is None:
            self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        else:
            self.qdrant = qdrant_client
        
        self.collection_name = collection_name
        
        # Lazy load model - chỉ load khi cần
        self._model = model
        self._processor = processor
        self._model_path = model_path
        self._model_loaded = model is not None
        self._device = "cuda" if hasattr(self, '_device') else "cpu"
    
    @property
    def model(self):
        """Lazy load model khi cần"""
        if not self._model_loaded:
            try:
                from transformers import CLIPModel, CLIPProcessor
            except ImportError as e:
                logger.error(f"❌ Error importing transformers: {e}")
                raise ImportError(
                    "transformers not available. "
                    "Install with: pip install transformers torch torchvision"
                ) from e
            
            model_to_load = self._model_path if self._model_path else MODEL_NAME
            logger.info(f"Loading CLIP model: {model_to_load}...")
            try:
                import torch
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = CLIPModel.from_pretrained(model_to_load).to(self._device)
                self._processor = CLIPProcessor.from_pretrained(model_to_load)
                self._model.eval()
                logger.info(f"✓ Model loaded on {self._device}")
            except Exception as e:
                logger.error(f"❌ Error loading model: {e}")
                raise
            self._model_loaded = True
        return self._model
    
    @property
    def processor(self):
        """Lazy load processor khi cần"""
        if not self._model_loaded:
            _ = self.model  # Trigger model loading
        return self._processor
    
    def encode_image(self, image: Image.Image) -> List[float]:
        """
        Encode image thành embedding vector
        
        Args:
            image: PIL Image
            
        Returns:
            Embedding vector (normalized)
        """
        import torch
        
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs['pixel_values'].to(self._device)
        
        with torch.no_grad():
            image_features = self.model.get_image_features(pixel_values=pixel_values)
            # Normalize embeddings
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        return image_features.cpu().numpy()[0].tolist()
    
    def encode_image_from_url(self, image_url: str) -> Optional[List[float]]:
        """
        Download và encode image từ URL
        
        Args:
            image_url: URL của ảnh
            
        Returns:
            Embedding vector hoặc None nếu lỗi
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(image_url, headers=headers, timeout=10)
            response.raise_for_status()
            
            image = Image.open(BytesIO(response.content)).convert('RGB')
            return self.encode_image(image)
        except Exception as e:
            logger.error(f"Error encoding image from URL {image_url}: {e}")
            return None
    
    def encode_text(self, text: str) -> List[float]:
        """
        Encode text thành embedding vector (CLIP có thể encode cả text và image)
        
        Args:
            text: Text query
            
        Returns:
            Embedding vector (normalized)
        """
        import torch
        
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        input_ids = inputs['input_ids'].to(self._device)
        attention_mask = inputs['attention_mask'].to(self._device)
        
        with torch.no_grad():
            text_features = self.model.get_text_features(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            # Normalize embeddings
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features.cpu().numpy()[0].tolist()
    
    def search_by_image(
        self,
        image: Union[Image.Image, str],
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[Filter] = None
    ) -> List[Dict]:
        """
        Tìm kiếm sách dựa trên ảnh (image-to-image search)
        
        Args:
            image: PIL Image hoặc URL của ảnh
            top_k: Số lượng kết quả trả về
            score_threshold: Ngưỡng score tối thiểu
            filter_condition: Filter condition cho Qdrant
            
        Returns:
            List các dict chứa book_id, score, và payload
        """
        # Encode image
        if isinstance(image, str):
            # URL hoặc file path
            if image.startswith('http://') or image.startswith('https://'):
                query_vector = self.encode_image_from_url(image)
            else:
                # File path
                query_vector = self.encode_image(Image.open(image).convert('RGB'))
        else:
            # PIL Image
            query_vector = self.encode_image(image)
        
        if query_vector is None:
            logger.error("Failed to encode image")
            return []
        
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
    
    def search_by_text(
        self,
        query_text: str,
        top_k: int = 10,
        score_threshold: Optional[float] = None,
        filter_condition: Optional[Filter] = None
    ) -> List[Dict]:
        """
        Tìm kiếm sách dựa trên text query (text-to-image search)
        CLIP cho phép so sánh text với image embeddings
        
        Args:
            query_text: Text query
            top_k: Số lượng kết quả trả về
            score_threshold: Ngưỡng score tối thiểu
            filter_condition: Filter condition cho Qdrant
            
        Returns:
            List các dict chứa book_id, score, và payload
        """
        # Encode text
        query_vector = self.encode_text(query_text)
        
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
        Tìm kiếm sách tương tự dựa trên book_id (image-to-image search)
        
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
        
        # Search tương tự trực tiếp với vector
        search_results = self.qdrant.search(
            collection_name=self.collection_name,
            query_vector=book_vector,
            limit=top_k + 1,  # +1 vì sẽ có chính book đó
            score_threshold=score_threshold
        )
        
        # Format kết quả
        results = []
        for result in search_results:
            # Lấy book_id từ payload thay vì từ point ID để tránh mismatch
            result_book_id = result.payload.get('book_id') if result.payload else result.id
            results.append({
                'book_id': result_book_id,
                'score': result.score,
                'payload': result.payload
            })
        
        return results
    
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


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Tạo ImageSearch instance
    searcher = ImageSearch()
    
    # Test search by text
    query = "sách về khoa học và công nghệ"
    logger.info(f"\n🔍 Searching images by text: '{query}'")
    
    results = searcher.search_by_text(query, top_k=5)
    
    logger.info(f"\n📚 Found {len(results)} results:")
    for i, result in enumerate(results, 1):
        logger.info(f"  {i}. Book ID: {result['book_id']}, Score: {result['score']:.4f}")

