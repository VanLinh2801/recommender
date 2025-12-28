"""
Example script: Load embeddings và test search
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from qdrant.load_embeddings import load_and_upsert_embeddings
from qdrant.search import BookSearch
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Example workflow"""
    
    logger.info("=" * 60)
    logger.info("Qdrant Embeddings Example")
    logger.info("=" * 60)
    
    # Step 1: Load embeddings vào Qdrant
    logger.info("\n📤 Step 1: Loading embeddings into Qdrant...")
    try:
        load_and_upsert_embeddings(recreate_collection=False)
        logger.info("✓ Embeddings loaded successfully")
    except Exception as e:
        logger.error(f"❌ Error loading embeddings: {e}")
        return
    
    # Step 2: Test search
    logger.info("\n🔍 Step 2: Testing semantic search...")
    searcher = BookSearch()
    
    # Test queries
    test_queries = [
        "sách về khoa học và công nghệ",
        "tiểu thuyết tình cảm lãng mạn",
        "sách dạy nấu ăn Việt Nam",
        "lịch sử và văn hóa Việt Nam",
        "sách thiếu nhi giáo dục"
    ]
    
    for query in test_queries:
        logger.info(f"\n  Query: '{query}'")
        results = searcher.search(query, top_k=5)
        
        if results:
            logger.info(f"    ✓ Found {len(results)} results:")
            for i, result in enumerate(results[:3], 1):
                logger.info(
                    f"      {i}. Book ID: {result['book_id']}, "
                    f"Score: {result['score']:.4f}"
                )
        else:
            logger.warning("    ⚠ No results found")
    
    # Step 3: Test similar books
    logger.info("\n📚 Step 3: Finding similar books...")
    test_book_id = 1
    similar = searcher.search_by_book_id(test_book_id, top_k=5)
    
    if similar:
        # Bỏ qua kết quả đầu tiên (chính nó)
        similar_books = [r for r in similar if r['book_id'] != test_book_id][:4]
        logger.info(f"  Books similar to Book ID {test_book_id}:")
        for i, result in enumerate(similar_books, 1):
            logger.info(
                f"    {i}. Book ID: {result['book_id']}, "
                f"Score: {result['score']:.4f}"
            )
    
    # Step 4: Collection info
    logger.info("\n📊 Step 4: Collection information...")
    info = searcher.get_collection_info()
    if info:
        logger.info(f"  - Collection: {info['name']}")
        logger.info(f"  - Total books: {info['points_count']}")
        logger.info(f"  - Vector size: {info['vector_size']}")
        logger.info(f"  - Distance metric: {info['distance']}")
    
    logger.info("\n✅ Example completed!")


if __name__ == "__main__":
    main()

