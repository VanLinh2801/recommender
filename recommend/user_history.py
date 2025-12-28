"""
Module quản lý lịch sử tương tác của người dùng
Lưu trữ và phân tích hành vi người dùng để cải thiện đề xuất
"""
import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

# Database path
DB_PATH = Path("data/user_history.db")


class UserHistory:
    """
    Class quản lý lịch sử tương tác của người dùng
    """
    
    def __init__(self, db_path: Path = DB_PATH):
        """
        Khởi tạo UserHistory
        
        Args:
            db_path: Đường dẫn đến database SQLite
        """
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
    
    def _init_database(self):
        """Khởi tạo database và các bảng cần thiết"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Bảng lưu trữ các tương tác
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                book_id TEXT NOT NULL,
                interaction_type TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,
                INDEX idx_user_id (user_id),
                INDEX idx_book_id (book_id),
                INDEX idx_timestamp (timestamp)
            )
        """)
        
        # Bảng lưu trữ profile người dùng (preferences, categories yêu thích)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                favorite_categories TEXT,
                favorite_authors TEXT,
                preferred_price_range TEXT,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Bảng lưu trữ ratings (nếu có)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                book_id TEXT NOT NULL,
                rating INTEGER NOT NULL CHECK(rating >= 1 AND rating <= 5),
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, book_id),
                INDEX idx_user_id (user_id),
                INDEX idx_book_id (book_id)
            )
        """)
        
        conn.commit()
        conn.close()
        logger.info(f"Database initialized at {self.db_path}")
    
    def log_interaction(
        self,
        user_id: str,
        book_id: str,
        interaction_type: str,
        metadata: Optional[Dict] = None
    ):
        """
        Ghi lại một tương tác của người dùng
        
        Args:
            user_id: ID của người dùng
            book_id: ID của sách
            interaction_type: Loại tương tác (view, click, favorite, cart_add, cart_remove, purchase)
            metadata: Thông tin bổ sung (dict)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        metadata_json = json.dumps(metadata) if metadata else None
        
        cursor.execute("""
            INSERT INTO interactions (user_id, book_id, interaction_type, metadata)
            VALUES (?, ?, ?, ?)
        """, (user_id, book_id, interaction_type, metadata_json))
        
        conn.commit()
        conn.close()
        logger.debug(f"Logged interaction: {user_id} - {book_id} - {interaction_type}")
    
    def get_user_interactions(
        self,
        user_id: str,
        interaction_type: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """
        Lấy lịch sử tương tác của người dùng
        
        Args:
            user_id: ID của người dùng
            interaction_type: Lọc theo loại tương tác (None = tất cả)
            limit: Giới hạn số lượng kết quả
            
        Returns:
            List các dict chứa thông tin tương tác
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        query = "SELECT * FROM interactions WHERE user_id = ?"
        params = [user_id]
        
        if interaction_type:
            query += " AND interaction_type = ?"
            params.append(interaction_type)
        
        query += " ORDER BY timestamp DESC"
        
        if limit:
            query += " LIMIT ?"
            params.append(limit)
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_user_book_interactions(
        self,
        user_id: str,
        book_id: str
    ) -> List[Dict]:
        """
        Lấy tất cả tương tác của người dùng với một cuốn sách cụ thể
        
        Args:
            user_id: ID của người dùng
            book_id: ID của sách
            
        Returns:
            List các dict chứa thông tin tương tác
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT * FROM interactions
            WHERE user_id = ? AND book_id = ?
            ORDER BY timestamp DESC
        """, (user_id, book_id))
        
        rows = cursor.fetchall()
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_user_favorite_books(self, user_id: str) -> List[str]:
        """
        Lấy danh sách sách yêu thích của người dùng
        
        Args:
            user_id: ID của người dùng
            
        Returns:
            List các book_id
        """
        interactions = self.get_user_interactions(user_id, interaction_type="favorite")
        return [interaction['book_id'] for interaction in interactions]
    
    def get_user_viewed_books(self, user_id: str, limit: int = 50) -> List[str]:
        """
        Lấy danh sách sách đã xem của người dùng
        
        Args:
            user_id: ID của người dùng
            limit: Số lượng tối đa
            
        Returns:
            List các book_id (không trùng lặp, mới nhất trước)
        """
        interactions = self.get_user_interactions(user_id, interaction_type="view", limit=limit * 2)
        seen = set()
        result = []
        for interaction in interactions:
            book_id = interaction['book_id']
            if book_id not in seen:
                seen.add(book_id)
                result.append(book_id)
                if len(result) >= limit:
                    break
        return result
    
    def get_user_cart_books(self, user_id: str) -> List[str]:
        """
        Lấy danh sách sách trong giỏ hàng của người dùng
        
        Args:
            user_id: ID của người dùng
            
        Returns:
            List các book_id (chỉ những sách đã thêm vào giỏ và chưa xóa)
        """
        interactions = self.get_user_interactions(user_id)
        cart_books = set()
        
        for interaction in interactions:
            book_id = interaction['book_id']
            if interaction['interaction_type'] == 'cart_add':
                cart_books.add(book_id)
            elif interaction['interaction_type'] == 'cart_remove':
                cart_books.discard(book_id)
        
        return list(cart_books)
    
    def get_user_preferences(
        self,
        user_id: str,
        books_df=None
    ) -> Dict:
        """
        Phân tích và trả về preferences của người dùng dựa trên lịch sử
        
        Args:
            user_id: ID của người dùng
            books_df: DataFrame chứa thông tin sách (optional, để tính preferences)
            
        Returns:
            Dict chứa preferences: favorite_categories, favorite_authors, etc.
        """
        try:
            import pandas as pd
        except ImportError:
            pd = None
        
        interactions = self.get_user_interactions(user_id)
        
        if not interactions:
            return {
                'favorite_categories': [],
                'favorite_authors': [],
                'total_interactions': 0
            }
        
        # Đếm tần suất tương tác với từng loại
        category_counts = defaultdict(int)
        author_counts = defaultdict(int)
        
        # Trọng số cho các loại tương tác
        weights = {
            'purchase': 5,
            'favorite': 3,
            'cart_add': 2,
            'view': 1,
            'click': 1
        }
        
        for interaction in interactions:
            weight = weights.get(interaction['interaction_type'], 1)
            book_id = interaction['book_id']
            
            # Nếu có books_df, lấy thông tin category và author
            if books_df is not None and pd is not None and not books_df.empty:
                book_info = books_df[books_df['id'] == book_id]
                if not book_info.empty:
                    book = book_info.iloc[0]
                    if 'category' in book.index and pd.notna(book.get('category')):
                        category_counts[book['category']] += weight
                    if 'author' in book.index and pd.notna(book.get('author')):
                        author_counts[book['author']] += weight
        
        # Sắp xếp và lấy top
        favorite_categories = sorted(
            category_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        favorite_authors = sorted(
            author_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:10]
        
        return {
            'favorite_categories': [cat for cat, _ in favorite_categories],
            'favorite_authors': [author for author, _ in favorite_authors],
            'category_scores': dict(favorite_categories),
            'author_scores': dict(favorite_authors),
            'total_interactions': len(interactions)
        }
    
    def add_rating(self, user_id: str, book_id: str, rating: int):
        """
        Thêm hoặc cập nhật rating của người dùng cho một cuốn sách
        
        Args:
            user_id: ID của người dùng
            book_id: ID của sách
            rating: Điểm đánh giá (1-5)
        """
        if not (1 <= rating <= 5):
            raise ValueError("Rating must be between 1 and 5")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT OR REPLACE INTO ratings (user_id, book_id, rating)
            VALUES (?, ?, ?)
        """, (user_id, book_id, rating))
        
        conn.commit()
        conn.close()
        logger.debug(f"Added rating: {user_id} - {book_id} - {rating}")
    
    def get_user_ratings(self, user_id: str) -> Dict[str, int]:
        """
        Lấy tất cả ratings của người dùng
        
        Args:
            user_id: ID của người dùng
            
        Returns:
            Dict {book_id: rating}
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT book_id, rating FROM ratings
            WHERE user_id = ?
        """, (user_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        return {book_id: rating for book_id, rating in rows}
    
    def get_book_statistics(self, book_id: str) -> Dict:
        """
        Lấy thống kê về một cuốn sách
        
        Args:
            book_id: ID của sách
            
        Returns:
            Dict chứa thống kê
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Đếm các loại tương tác
        cursor.execute("""
            SELECT interaction_type, COUNT(*) as count
            FROM interactions
            WHERE book_id = ?
            GROUP BY interaction_type
        """, (book_id,))
        
        interaction_counts = dict(cursor.fetchall())
        
        # Đếm số người dùng unique
        cursor.execute("""
            SELECT COUNT(DISTINCT user_id) as unique_users
            FROM interactions
            WHERE book_id = ?
        """, (book_id,))
        
        unique_users = cursor.fetchone()[0]
        
        # Lấy rating trung bình
        cursor.execute("""
            SELECT AVG(rating) as avg_rating, COUNT(*) as rating_count
            FROM ratings
            WHERE book_id = ?
        """, (book_id,))
        
        rating_result = cursor.fetchone()
        avg_rating = rating_result[0] if rating_result[0] else None
        rating_count = rating_result[1]
        
        conn.close()
        
        return {
            'interaction_counts': interaction_counts,
            'unique_users': unique_users,
            'avg_rating': round(avg_rating, 2) if avg_rating else None,
            'rating_count': rating_count
        }
    
    def get_similar_users(
        self,
        user_id: str,
        min_common_books: int = 3
    ) -> List[Tuple[str, int, float]]:
        """
        Tìm người dùng tương tự dựa trên sách đã tương tác
        
        Args:
            user_id: ID của người dùng
            min_common_books: Số sách chung tối thiểu
            
        Returns:
            List các tuple (similar_user_id, common_books_count, similarity_score)
        """
        # Lấy danh sách sách đã tương tác của user
        user_interactions = self.get_user_interactions(user_id)
        user_books = set(interaction['book_id'] for interaction in user_interactions)
        
        if not user_books:
            return []
        
        # Tìm các user khác đã tương tác với cùng sách
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        placeholders = ','.join(['?'] * len(user_books))
        cursor.execute(f"""
            SELECT user_id, COUNT(DISTINCT book_id) as common_count
            FROM interactions
            WHERE user_id != ? AND book_id IN ({placeholders})
            GROUP BY user_id
            HAVING common_count >= ?
            ORDER BY common_count DESC
        """, [user_id] + list(user_books) + [min_common_books])
        
        results = cursor.fetchall()
        conn.close()
        
        # Tính similarity score (Jaccard similarity)
        similar_users = []
        for other_user_id, common_count in results:
            other_interactions = self.get_user_interactions(other_user_id)
            other_books = set(interaction['book_id'] for interaction in other_interactions)
            
            # Jaccard similarity
            intersection = len(user_books & other_books)
            union = len(user_books | other_books)
            similarity = intersection / union if union > 0 else 0
            
            similar_users.append((other_user_id, common_count, similarity))
        
        # Sắp xếp theo similarity
        similar_users.sort(key=lambda x: x[2], reverse=True)
        
        return similar_users



