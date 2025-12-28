"""
Trang Chi Tiết Sản Phẩm - Hiển thị thông tin chi tiết và sản phẩm liên quan
"""
import streamlit as st
import pandas as pd
import polars as pl
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils import get_or_create_user_id, track_interaction, get_user_history

st.set_page_config(
    page_title="Chi Tiết Sản Phẩm - Book Recommender",
    page_icon="📖",
    layout="wide"
)

# Load data function
@st.cache_data
def load_books():
    """Load books data from parquet file"""
    data_path = Path("data/processed/books_clean.parquet")
    if not data_path.exists():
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

# Get related books function
def get_related_books(df, current_book, limit=6):
    """Lấy sách liên quan dựa trên category, author"""
    if df.empty or current_book is None:
        return pd.DataFrame()
    
    related = pd.DataFrame()
    
    # Same category
    if 'category' in df.columns and 'category' in current_book.index:
        category = current_book.get('category')
        if pd.notna(category):
            same_category = df[
                (df['category'] == category) & 
                (df['id'] != current_book.get('id'))
            ]
            related = pd.concat([related, same_category])
    
    # Same author
    if 'author' in df.columns and 'author' in current_book.index:
        author = current_book.get('author')
        if pd.notna(author):
            same_author = df[
                (df['author'] == author) & 
                (df['id'] != current_book.get('id'))
            ]
            related = pd.concat([related, same_author])
    
    # Remove duplicates
    related = related.drop_duplicates(subset=['id'] if 'id' in related.columns else [])
    
    # If not enough, add random books
    if len(related) < limit:
        remaining = limit - len(related)
        other_books = df[~df['id'].isin(related.get('id', []))].sample(min(remaining, len(df)))
        related = pd.concat([related, other_books])
    
    return related.head(limit)

# Main content
st.title("📖 Chi Tiết Sản Phẩm")
st.markdown("---")

if st.session_state.books_df.empty:
    st.error("Không có dữ liệu sách.")
    st.stop()

# Get book ID from query params or session state
book_id = None
if 'selected_book_id' in st.session_state:
    book_id = st.session_state.selected_book_id
else:
    # Allow user to select book
    book_titles = st.session_state.books_df.get('title', pd.Series()).tolist()
    if book_titles:
        selected_title = st.selectbox("Chọn sách để xem chi tiết:", book_titles)
        book_id = st.session_state.books_df[st.session_state.books_df['title'] == selected_title].iloc[0].get('id')

if book_id is None:
    st.warning("Vui lòng chọn một cuốn sách từ Trang Chủ hoặc chọn từ dropdown trên.")
    st.stop()

# Get book details
book = st.session_state.books_df[st.session_state.books_df['id'] == book_id]
if book.empty:
    st.error("Không tìm thấy sách với ID này.")
    st.stop()

book = book.iloc[0]

# Track view of book detail page
book_id = book.get('id')
if book_id:
    track_interaction(book_id, "view", {"page": "detail"})

# Display book details
col1, col2 = st.columns([1, 2])

with col1:
    # Book cover
    if 'cover_image' in book.index and pd.notna(book.get('cover_image')):
        try:
            st.image(book['cover_image'], use_container_width=True)
        except:
            st.image("https://via.placeholder.com/300x400?text=No+Image", use_container_width=True)
    else:
        st.image("https://via.placeholder.com/300x400?text=No+Image", use_container_width=True)
    
    # Quick info
    st.markdown("### Thông tin nhanh")
    info_items = []
    if 'author' in book.index and pd.notna(book.get('author')):
        info_items.append(f"**Tác giả:** {book['author']}")
    if 'category' in book.index and pd.notna(book.get('category')):
        info_items.append(f"**Thể loại:** {book['category']}")
    if 'publisher' in book.index and pd.notna(book.get('publisher')):
        info_items.append(f"**Nhà xuất bản:** {book['publisher']}")
    if 'publish_year' in book.index and pd.notna(book.get('publish_year')):
        info_items.append(f"**Năm xuất bản:** {int(book['publish_year'])}")
    if 'pages' in book.index and pd.notna(book.get('pages')):
        info_items.append(f"**Số trang:** {int(book['pages'])}")
    if 'price' in book.index and pd.notna(book.get('price')):
        info_items.append(f"**Giá:** {int(book['price']):,} VND")
    
    for item in info_items:
        st.markdown(item)

with col2:
    # Book title
    title = book.get('title', 'N/A')
    st.markdown(f"# {title}")
    
    # Description
    if 'description' in book.index and pd.notna(book.get('description')):
        st.markdown("### Mô tả")
        description = str(book['description'])
        st.markdown(description)
    else:
        st.info("Không có mô tả cho cuốn sách này.")
    
    # Action buttons
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("🛒 Thêm vào giỏ", use_container_width=True):
            track_interaction(book_id, "cart_add", {"page": "detail"})
            st.success("Đã thêm vào giỏ hàng!")
    with col_btn2:
        if st.button("❤️ Yêu thích", use_container_width=True):
            track_interaction(book_id, "favorite", {"page": "detail"})
            st.success("Đã thêm vào danh sách yêu thích!")

# Related books
st.markdown("---")
st.subheader("📚 Sản phẩm liên quan")
related_books = get_related_books(st.session_state.books_df, book, limit=6)

# Track views for related books (once per page load)
if len(related_books) > 0:
    related_key = f"related_views_{book_id}"
    if related_key not in st.session_state:
        for _, related_book in related_books.iterrows():
            related_id = related_book.get('id')
            if related_id:
                track_interaction(related_id, "view", {"page": "detail", "source": "related"})
        st.session_state[related_key] = True

if len(related_books) > 0:
    cols = st.columns(3)
    for idx, (_, related_book) in enumerate(related_books.iterrows()):
        col = cols[idx % 3]
        
        with col:
            with st.container():
                # Book cover
                if 'cover_image' in related_book.index and pd.notna(related_book.get('cover_image')):
                    try:
                        st.image(related_book['cover_image'], use_container_width=True)
                    except:
                        st.image("https://via.placeholder.com/200x300?text=No+Image", use_container_width=True)
                else:
                    st.image("https://via.placeholder.com/200x300?text=No+Image", use_container_width=True)
                
                # Book title
                related_title = related_book.get('title', 'N/A')
                st.markdown(f"**{related_title[:40]}...**" if len(str(related_title)) > 40 else f"**{related_title}**")
                
                # Author
                if 'author' in related_book.index and pd.notna(related_book.get('author')):
                    st.caption(f"👤 {related_book['author']}")
                
                # Price
                if 'price' in related_book.index and pd.notna(related_book.get('price')):
                    st.markdown(f"💰 **{int(related_book['price']):,} VND**")
                
                # Button to view details
                related_id = related_book.get('id')
                if st.button(f"Xem chi tiết", key=f"related_{related_id}", use_container_width=True):
                    track_interaction(related_id, "click", {"page": "detail", "source": "related"})
                    st.session_state.selected_book_id = related_id
                    st.rerun()
                
                st.markdown("---")
else:
    st.info("Không có sách liên quan.")

