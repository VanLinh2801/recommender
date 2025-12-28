"""
Qdrant utilities for book embeddings
"""

from .load_embeddings import load_and_upsert_embeddings

# Lazy import BookSearch để tránh lỗi PyTorch DLL khi import module
def _lazy_import_book_search():
    """Lazy import BookSearch"""
    from .search import BookSearch
    return BookSearch

# Export function để lazy load
def get_book_search(*args, **kwargs):
    """Get BookSearch instance (lazy import)"""
    BookSearch = _lazy_import_book_search()
    return BookSearch(*args, **kwargs)

__all__ = ['load_and_upsert_embeddings', 'get_book_search']

# For backward compatibility, try to import BookSearch but don't fail if it doesn't work
try:
    from .search import BookSearch
    __all__.append('BookSearch')
except Exception:
    # BookSearch not available (likely due to PyTorch issues)
    pass

