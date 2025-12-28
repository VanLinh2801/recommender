"""
Trang Chủ - Hiển thị sản phẩm được đề xuất
"""
import streamlit as st
import pandas as pd
import polars as pl
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils import get_or_create_user_id, track_interaction, get_user_history
from recommend.recommender import BookRecommender

st.set_page_config(
    page_title="Trang Chủ - Book Recommender",
    page_icon="🏠",
    layout="wide"
)

# Load data function
@st.cache_data
def load_books():
    """Load books data from parquet file"""
    data_path = Path("data/processed/books_clean.parquet")
    if not data_path.exists():
        st.error(f"Không tìm thấy file dữ liệu tại: {data_path}")
        return pd.DataFrame()
    
    try:
        df = pl.read_parquet(data_path).to_pandas()
        return df
    except Exception as e:
        st.error(f"Lỗi khi đọc dữ liệu: {e}")
        return pd.DataFrame()

# Initialize session state
if 'books_df' not in st.session_state:
    st.session_state.books_df = load_books()

# Recommendation function với user history
@st.cache_resource
def get_recommender():
    """Get or create BookRecommender instance"""
    user_history = get_user_history()
    return BookRecommender(user_history=user_history)

def get_recommended_books(df, limit=12):
    """Lấy sách đề xuất dựa trên lịch sử người dùng"""
    if df.empty:
        return df
    
    try:
        user_id = get_or_create_user_id()
        recommender = get_recommender()
        
        # Lấy recommendations từ recommender
        recommended_book_ids = recommender.get_recommendations_simple(user_id, limit=limit, books_df=df)
        
        if recommended_book_ids:
            # Lọc df theo recommended IDs
            recommended = df[df['id'].isin(recommended_book_ids)]
            # Sắp xếp theo thứ tự trong recommended_book_ids
            id_to_order = {book_id: i for i, book_id in enumerate(recommended_book_ids)}
            recommended['_order'] = recommended['id'].map(id_to_order)
            recommended = recommended.sort_values('_order').drop('_order', axis=1)
            return recommended.head(limit)
    except Exception as e:
        st.warning(f"Không thể lấy đề xuất từ lịch sử: {e}. Sử dụng đề xuất mặc định.")
    
    # Fallback: lấy ngẫu nhiên hoặc theo category phổ biến
    if 'category' in df.columns:
        top_categories = df['category'].value_counts().head(3).index.tolist()
        recommended = df[df['category'].isin(top_categories)].sample(min(limit, len(df)))
    else:
        recommended = df.sample(min(limit, len(df)))
    
    return recommended.head(limit)

# Main content
st.title("🏠 Trang Chủ")
st.markdown("### Sản phẩm được đề xuất cho bạn")
st.markdown("---")

if not st.session_state.books_df.empty:
    # Get recommended books
    recommended_books = get_recommended_books(st.session_state.books_df, limit=12)
    
    if len(recommended_books) > 0:
        st.subheader(f"📚 {len(recommended_books)} sách đề xuất")
        
        # Track views for all displayed books (once per page load)
        if 'home_views_tracked' not in st.session_state:
            for _, book in recommended_books.iterrows():
                book_id = book.get('id')
                if book_id:
                    track_interaction(book_id, "view", {"page": "home"})
            st.session_state.home_views_tracked = True
        
        # Display books in grid
        cols = st.columns(4)
        for idx, (_, book) in enumerate(recommended_books.iterrows()):
            col = cols[idx % 4]
            
            with col:
                with st.container():
                    # Book cover
                    if 'cover_image' in book.index and pd.notna(book.get('cover_image')):
                        try:
                            st.image(book['cover_image'], use_container_width=True)
                        except:
                            st.image("https://via.placeholder.com/200x300?text=No+Image", use_container_width=True)
                    else:
                        st.image("https://via.placeholder.com/200x300?text=No+Image", use_container_width=True)
                    
                    # Book title
                    title = book.get('title', 'N/A')
                    st.markdown(f"**{title[:50]}...**" if len(str(title)) > 50 else f"**{title}**")
                    
                    # Author
                    if 'author' in book.index and pd.notna(book.get('author')):
                        st.caption(f"👤 {book['author']}")
                    
                    # Category
                    if 'category' in book.index and pd.notna(book.get('category')):
                        st.caption(f"📂 {book['category']}")
                    
                    # Price
                    if 'price' in book.index and pd.notna(book.get('price')):
                        st.markdown(f"💰 **{int(book['price']):,} VND**")
                    
                    # Button to view details
                    book_id = book.get('id', idx)
                    if st.button(f"Xem chi tiết", key=f"view_{book_id}", use_container_width=True):
                        # Track click interaction
                        track_interaction(book_id, "click", {"page": "home"})
                        st.session_state.selected_book_id = book_id
                        st.switch_page("pages/2_📖_Chi_Tiết_Sản_Phẩm.py")
                    
                    st.markdown("---")
    else:
        st.warning("Không có sách đề xuất.")
else:
    st.error("Không có dữ liệu sách. Vui lòng kiểm tra file dữ liệu.")

# Stats
if not st.session_state.books_df.empty:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tổng số sách", len(st.session_state.books_df))
    with col2:
        if 'category' in st.session_state.books_df.columns:
            st.metric("Số thể loại", st.session_state.books_df['category'].nunique())
    with col3:
        if 'author' in st.session_state.books_df.columns:
            st.metric("Số tác giả", st.session_state.books_df['author'].nunique())

