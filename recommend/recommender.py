"""
Main recommendation engine với hỗ trợ user history
"""
import polars as pl
from typing import List, Dict, Optional
import redis
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from .user_history import UserHistory

try:
    import pandas as pd
except ImportError:
    pd = None

class BookRecommender:
    def __init__(
        self,
        redis_client: Optional[redis.Redis] = None,
        qdrant_client: Optional[QdrantClient] = None,
        user_history: Optional[UserHistory] = None
    ):
        self.redis = redis_client
        self.qdrant = qdrant_client
        self.collection_name = "books"
        self.user_history = user_history or UserHistory()
        
    def initialize_collection(self):
        """Initialize Qdrant collection if it doesn't exist"""
        if self.qdrant is None:
            return
        try:
            self.qdrant.get_collection(self.collection_name)
        except:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=128, distance=Distance.COSINE)
            )
    
    def get_recommendations(
        self,
        user_id: str,
        limit: int = 10,
        books_df=None
    ) -> List[Dict]:
        """
        Get book recommendations for a user dựa trên lịch sử
        
        Args:
            user_id: ID của người dùng
            limit: Số lượng đề xuất
            books_df: DataFrame chứa thông tin sách
            
        Returns:
            List các dict chứa book_id và score
        """
        if books_df is None or books_df.empty:
            return []
        
        # Lấy preferences của người dùng
        preferences = self.user_history.get_user_preferences(user_id, books_df)
        
        # Lấy các sách đã tương tác để loại trừ
        viewed_books = set(self.user_history.get_user_viewed_books(user_id, limit=100))
        favorite_books = set(self.user_history.get_user_favorite_books(user_id))
        cart_books = set(self.user_history.get_user_cart_books(user_id))
        excluded_books = viewed_books | favorite_books | cart_books
        
        # Strategy 1: Content-based filtering dựa trên preferences
        recommendations = []
        
        # Ưu tiên sách từ categories yêu thích
        if preferences['favorite_categories']:
            for category in preferences['favorite_categories'][:5]:  # Top 5 categories
                    if pd is not None:
                        category_books = books_df[
                            (books_df['category'] == category) &
                            (~books_df['id'].isin(excluded_books))
                        ]
                    else:
                        # Fallback cho polars
                        category_books = books_df.filter(
                            (pl.col('category') == category) &
                            (~pl.col('id').is_in(excluded_books))
                        )
                    
                    if not category_books.empty:
                        # Tính score dựa trên category score và rating (nếu có)
                        if pd is not None:
                            for _, book in category_books.iterrows():
                                score = preferences['category_scores'].get(category, 1)
                                if 'rating' in book.index and pd.notna(book.get('rating')):
                                    score *= (1 + float(book['rating']) / 5)  # Boost nếu có rating cao
                                recommendations.append({
                                    'book_id': book['id'],
                                    'score': score,
                                    'reason': f'Category: {category}'
                                })
                        else:
                            # Polars version
                            for row in category_books.iter_rows(named=True):
                                score = preferences['category_scores'].get(category, 1)
                                if 'rating' in row and row['rating'] is not None:
                                    score *= (1 + float(row['rating']) / 5)
                                recommendations.append({
                                    'book_id': row['id'],
                                    'score': score,
                                    'reason': f'Category: {category}'
                                })
        
        # Ưu tiên sách từ authors yêu thích
        if preferences['favorite_authors']:
            for author in preferences['favorite_authors'][:5]:  # Top 5 authors
                if pd is not None:
                    author_books = books_df[
                        (books_df['author'] == author) &
                        (~books_df['id'].isin(excluded_books))
                    ]
                else:
                    author_books = books_df.filter(
                        (pl.col('author') == author) &
                        (~pl.col('id').is_in(excluded_books))
                    )
                
                if not author_books.empty:
                    if pd is not None:
                        for _, book in author_books.iterrows():
                            score = preferences['author_scores'].get(author, 1) * 0.8  # Slightly lower weight
                            if 'rating' in book.index and pd.notna(book.get('rating')):
                                score *= (1 + float(book['rating']) / 5)
                            recommendations.append({
                                'book_id': book['id'],
                                'score': score,
                                'reason': f'Author: {author}'
                            })
                    else:
                        for row in author_books.iter_rows(named=True):
                            score = preferences['author_scores'].get(author, 1) * 0.8
                            if 'rating' in row and row['rating'] is not None:
                                score *= (1 + float(row['rating']) / 5)
                            recommendations.append({
                                'book_id': row['id'],
                                'score': score,
                                'reason': f'Author: {author}'
                            })
        
        # Strategy 2: Collaborative filtering - sách từ similar users
        similar_users = self.user_history.get_similar_users(user_id, min_common_books=2)
        for similar_user_id, common_count, similarity in similar_users[:5]:  # Top 5 similar users
            similar_user_favorites = self.user_history.get_user_favorite_books(similar_user_id)
            if pd is not None:
                book_ids_in_df = set(books_df['id'].values)
            else:
                book_ids_in_df = set(books_df['id'].to_list())
            
            for book_id in similar_user_favorites[:10]:
                if book_id not in excluded_books and book_id in book_ids_in_df:
                    recommendations.append({
                        'book_id': book_id,
                        'score': similarity * 2,  # Weight based on similarity
                        'reason': f'Similar users liked this'
                    })
        
        # Strategy 3: Popular books (nếu chưa có đủ recommendations)
        if len(recommendations) < limit:
            # Lấy sách phổ biến (có nhiều tương tác)
            if pd is not None:
                popular_books = books_df[
                    ~books_df['id'].isin(excluded_books)
                ]
                if 'rating' in popular_books.columns:
                    popular_books = popular_books.sort_values('rating', ascending=False, na_position='last')
                else:
                    popular_books = popular_books.sample(frac=1)  # Random nếu không có rating
                
                for _, book in popular_books.head(limit - len(recommendations)).iterrows():
                    recommendations.append({
                        'book_id': book['id'],
                        'score': 0.5,  # Lower score for popular
                        'reason': 'Popular books'
                    })
            else:
                # Polars version
                popular_books = books_df.filter(
                    ~pl.col('id').is_in(excluded_books)
                )
                if 'rating' in popular_books.columns:
                    popular_books = popular_books.sort('rating', descending=True)
                else:
                    popular_books = popular_books.sample(fraction=1.0)
                
                for row in popular_books.head(limit - len(recommendations)).iter_rows(named=True):
                    recommendations.append({
                        'book_id': row['id'],
                        'score': 0.5,
                        'reason': 'Popular books'
                    })
        
        # Loại bỏ trùng lặp và sắp xếp theo score
        seen = set()
        unique_recommendations = []
        for rec in recommendations:
            if rec['book_id'] not in seen:
                seen.add(rec['book_id'])
                unique_recommendations.append(rec)
        
        # Sắp xếp theo score
        unique_recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return unique_recommendations[:limit]
    
    def get_recommendations_simple(
        self,
        user_id: str,
        limit: int = 10,
        books_df=None
    ) -> List[str]:
        """
        Get simple recommendations - chỉ trả về list book_id
        
        Args:
            user_id: ID của người dùng
            limit: Số lượng đề xuất
            books_df: DataFrame chứa thông tin sách
            
        Returns:
            List các book_id
        """
        recommendations = self.get_recommendations(user_id, limit, books_df)
        return [rec['book_id'] for rec in recommendations]

