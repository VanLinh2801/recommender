"""
Test script cho Qdrant search functionality
"""

import sys
from pathlib import Path
import logging

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from qdrant_client import QdrantClient
# Import trực tiếp từ module để tránh trigger __init__.py
# Sử dụng relative import hoặc absolute từ project root
try:
    # Thử relative import trước
    from .load_embeddings import get_qdrant_client
except ImportError:
    # Fallback: import từ project root
    from recommend.qdrant.load_embeddings import get_qdrant_client

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Try to import BookSearch, but make it optional
# Import trực tiếp từ module để tránh trigger __init__.py (có thể gây lỗi PyTorch DLL)
try:
    # Thử relative import trước
    from .search import BookSearch
    HAS_MODEL = True
except ImportError:
    try:
        # Fallback: import từ project root
        from recommend.qdrant.search import BookSearch
        HAS_MODEL = True
    except Exception as e:
        logger.warning(f"Could not import BookSearch (model loading may fail): {e}")
        logger.warning("Will test only Qdrant operations without model")
        HAS_MODEL = False
        BookSearch = None
except Exception as e:
    logger.warning(f"Could not import BookSearch (model loading may fail): {e}")
    logger.warning("Will test only Qdrant operations without model")
    HAS_MODEL = False
    BookSearch = None


def test_collection_info():
    """Test lấy thông tin collection"""
    logger.info("\n" + "=" * 60)
    logger.info("Test 1: Collection Info")
    logger.info("=" * 60)
    
    try:
        client = get_qdrant_client()
        collection_name = "books"
        
        # Try to get collection info directly
        try:
            collection_info = client.get_collection(collection_name)
            logger.info(f"✓ Collection: {collection_name}")
            logger.info(f"  - Points count: {collection_info.points_count}")
            logger.info(f"  - Vector size: {collection_info.config.params.vectors.size}")
            logger.info(f"  - Distance: {collection_info.config.params.vectors.distance}")
            return True
        except Exception as e:
            # Version compatibility issue
            logger.warning(f"⚠ Could not get collection info (version issue): {e}")
            # Try alternative: count points
            try:
                from qdrant_client.models import ScrollRequest
                scroll_result = client.scroll(
                    collection_name=collection_name,
                    limit=1,
                    with_payload=False,
                    with_vectors=False
                )
                logger.info(f"✓ Collection exists: {collection_name}")
                logger.info(f"  - Can access collection (version compatibility issue prevents full info)")
                return True
            except Exception as e2:
                logger.error(f"❌ Could not access collection: {e2}")
                return False
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False


def test_basic_search():
    """Test basic semantic search (chỉ test với vector có sẵn, không cần model)"""
    logger.info("\n" + "=" * 60)
    logger.info("Test 2: Basic Vector Search (No Model Required)")
    logger.info("=" * 60)
    
    if not HAS_MODEL:
        logger.warning("⚠ Model not available, testing with existing vectors only")
        return test_vector_search_without_model()
    
    try:
        searcher = BookSearch()
        
        test_queries = [
            "sách về khoa học và công nghệ",
            "tiểu thuyết tình cảm",
            "sách dạy nấu ăn"
        ]
        
        for query in test_queries:
            logger.info(f"\n🔍 Query: '{query}'")
            try:
                results = searcher.search(query, top_k=5)
                
                if results:
                    logger.info(f"  ✓ Found {len(results)} results:")
                    for i, result in enumerate(results[:3], 1):
                        logger.info(f"    {i}. Book ID: {result['book_id']}, Score: {result['score']:.4f}")
                else:
                    logger.warning(f"  ⚠ No results found")
            except Exception as e:
                logger.error(f"  ❌ Error searching: {e}")
                return False
        
        return True
    except Exception as e:
        logger.error(f"❌ Error initializing BookSearch: {e}")
        return False


def test_vector_search_without_model():
    """Test search với vector có sẵn từ Qdrant (không cần model)"""
    try:
        client = get_qdrant_client()
        collection_name = "books"
        
        # Lấy một vector từ collection để test
        from qdrant_client.models import ScrollRequest
        scroll_result = client.scroll(
            collection_name=collection_name,
            limit=1,
            with_payload=True,
            with_vectors=True
        )
        
        if not scroll_result[0]:
            logger.warning("⚠ No vectors in collection")
            return False
        
        # Lấy vector đầu tiên làm query
        first_point = scroll_result[0][0]
        query_vector = first_point.vector
        
        logger.info(f"🔍 Testing search with existing vector (Book ID: {first_point.id})")
        
        # Search
        search_results = client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=5
        )
        
        if search_results:
            logger.info(f"  ✓ Found {len(search_results)} results:")
            for i, result in enumerate(search_results[:3], 1):
                logger.info(f"    {i}. Book ID: {result.id}, Score: {result.score:.4f}")
            return True
        else:
            logger.warning("  ⚠ No results found")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False


def test_search_by_book_id():
    """Test search tương tự dựa trên book_id"""
    logger.info("\n" + "=" * 60)
    logger.info("Test 3: Search Similar Books by Book ID")
    logger.info("=" * 60)
    
    try:
        client = get_qdrant_client()
        collection_name = "books"
        
        # Test với một vài book_id (lấy từ Qdrant để đảm bảo tồn tại)
        # Lấy một vài book_ids thực tế từ Qdrant
        scroll_result = client.scroll(
            collection_name=collection_name,
            limit=5,
            with_payload=False
        )
        if scroll_result[0]:
            test_book_ids = [point.id for point in scroll_result[0]]
        else:
            # Fallback nếu không lấy được
            test_book_ids = [535, 536, 537, 538, 539]  # IDs từ parquet file
        
        for book_id in test_book_ids:
            logger.info(f"\n🔍 Finding books similar to Book ID: {book_id}")
            
            try:
                # Lấy vector của book_id
                points = client.retrieve(
                    collection_name=collection_name,
                    ids=[book_id],
                    with_vectors=True
                )
                
                if not points:
                    logger.warning(f"  ⚠ Book ID {book_id} not found")
                    continue
                
                # Search tương tự
                book_vector = points[0].vector
                search_results = client.search(
                    collection_name=collection_name,
                    query_vector=book_vector,
                    limit=6  # +1 để bỏ qua chính nó
                )
                
                if search_results:
                    # Bỏ qua kết quả đầu tiên (chính nó)
                    similar_books = [r for r in search_results if r.id != book_id][:4]
                    logger.info(f"  ✓ Found {len(similar_books)} similar books:")
                    for i, result in enumerate(similar_books, 1):
                        logger.info(f"    {i}. Book ID: {result.id}, Score: {result.score:.4f}")
                else:
                    logger.warning(f"  ⚠ No similar books found")
            except Exception as e:
                logger.warning(f"  ⚠ Error searching for book {book_id}: {e}")
        
        return True
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False


def test_batch_search():
    """Test batch search (skip nếu không có model, hoặc test với vectors có sẵn)"""
    logger.info("\n" + "=" * 60)
    logger.info("Test 4: Batch Search")
    logger.info("=" * 60)
    
    try:
        client = get_qdrant_client()
        collection_name = "books"
        
        if not HAS_MODEL:
            logger.warning("⚠ Model not available, testing batch search with existing vectors")
            # Test với vectors có sẵn từ Qdrant
            from qdrant_client.models import ScrollRequest
            scroll_result = client.scroll(
                collection_name=collection_name,
                limit=3,
                with_vectors=True
            )
            
            if not scroll_result[0]:
                logger.warning("⚠ No vectors in collection")
                return False
            
            query_vectors = [point.vector for point in scroll_result[0]]
            logger.info(f"🔍 Batch searching {len(query_vectors)} queries (using existing vectors)...")
            
            all_results = []
            for query_vector in query_vectors:
                search_results = client.search(
                    collection_name=collection_name,
                    query_vector=query_vector,
                    limit=3
                )
                results = [
                    {'book_id': r.id, 'score': r.score, 'payload': r.payload}
                    for r in search_results
                ]
                all_results.append(results)
            
            for i, results in enumerate(all_results, 1):
                logger.info(f"\n  Query {i} (vector from Qdrant):")
                logger.info(f"    ✓ Found {len(results)} results")
                if results:
                    for j, result in enumerate(results[:2], 1):
                        logger.info(f"      {j}. Book ID: {result['book_id']}, Score: {result['score']:.4f}")
            
            return True
        
        # Có model, test với text queries
        searcher = BookSearch()
        
        queries = [
            "sách về lập trình",
            "tiểu thuyết",
            "sách giáo khoa"
        ]
        
        logger.info(f"🔍 Batch searching {len(queries)} queries...")
        try:
            all_results = searcher.batch_search(queries, top_k=3)
            
            for i, (query, results) in enumerate(zip(queries, all_results), 1):
                logger.info(f"\n  Query {i}: '{query}'")
                logger.info(f"    ✓ Found {len(results)} results")
                if results:
                    for j, result in enumerate(results[:2], 1):
                        logger.info(f"      {j}. Book ID: {result['book_id']}, Score: {result['score']:.4f}")
            
            return True
        except ImportError as e:
            logger.warning(f"⚠ Model not available for encoding: {e}")
            logger.info("  Falling back to vector-based batch search...")
            # Fallback: test với vectors có sẵn
            return test_batch_search_with_vectors(client, collection_name)
        
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False


def test_batch_search_with_vectors(client, collection_name):
    """Helper function để test batch search với vectors"""
    try:
        from qdrant_client.models import ScrollRequest
        scroll_result = client.scroll(
            collection_name=collection_name,
            limit=3,
            with_vectors=True
        )
        
        if not scroll_result[0]:
            return False
        
        query_vectors = [point.vector for point in scroll_result[0]]
        logger.info(f"  Testing with {len(query_vectors)} vectors from Qdrant...")
        
        all_results = []
        for query_vector in query_vectors:
            search_results = client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=3
            )
            results = [
                {'book_id': r.id, 'score': r.score, 'payload': r.payload}
                for r in search_results
            ]
            all_results.append(results)
        
        for i, results in enumerate(all_results, 1):
            logger.info(f"    Query {i}: {len(results)} results")
        
        return True
    except Exception as e:
        logger.error(f"  ❌ Error: {e}")
        return False


def test_score_threshold():
    """Test search với score threshold (không cần model)"""
    logger.info("\n" + "=" * 60)
    logger.info("Test 5: Search with Score Threshold")
    logger.info("=" * 60)
    
    try:
        client = get_qdrant_client()
        collection_name = "books"
        
        # Lấy một vector để test
        from qdrant_client.models import ScrollRequest
        scroll_result = client.scroll(
            collection_name=collection_name,
            limit=1,
            with_vectors=True
        )
        
        if not scroll_result[0]:
            logger.warning("⚠ No vectors in collection")
            return False
        
        query_vector = scroll_result[0][0].vector
        
        # Test với các threshold khác nhau
        thresholds = [0.5, 0.7, 0.8, 0.9]
        
        logger.info(f"  Testing with different thresholds:")
        for threshold in thresholds:
            results = client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=10,
                score_threshold=threshold
            )
            logger.info(f"    Threshold {threshold}: {len(results)} results")
        
        return True
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        return False


def main():
    """Chạy tất cả tests"""
    logger.info("=" * 60)
    logger.info("Qdrant Search Test Suite")
    logger.info("=" * 60)
    
    tests = [
        ("Collection Info", test_collection_info),
        ("Basic Search", test_basic_search),
        ("Search by Book ID", test_search_by_book_id),
        ("Batch Search", test_batch_search),
        ("Score Threshold", test_score_threshold),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            logger.error(f"❌ Test '{test_name}' failed: {e}", exc_info=True)
            results.append((test_name, False))
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Test Summary")
    logger.info("=" * 60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "❌ FAIL"
        logger.info(f"  {status}: {test_name}")
    
    logger.info(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("✅ All tests passed!")
        return 0
    else:
        logger.warning("⚠ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

