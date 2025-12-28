"""
Trang Danh Mục - Hiển thị sản phẩm theo danh mục
"""
import streamlit as st
import pandas as pd
import polars as pl
from pathlib import Path

st.set_page_config(
    page_title="Danh Mục - Book Recommender",
    page_icon="📂",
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

# Main content
st.title("📂 Danh Mục")
st.markdown("---")

if st.session_state.books_df.empty:
    st.error("Không có dữ liệu sách.")
    st.stop()

# Category selection
if 'category' in st.session_state.books_df.columns:
    categories = ['Tất cả'] + sorted(st.session_state.books_df['category'].dropna().unique().tolist())
    selected_category = st.selectbox("Chọn danh mục:", categories)
    
    # Filter by category
    if selected_category == 'Tất cả':
        filtered_df = st.session_state.books_df.copy()
    else:
        filtered_df = st.session_state.books_df[st.session_state.books_df['category'] == selected_category]
    
    # Display stats
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Tổng số sách", len(st.session_state.books_df))
    with col2:
        st.metric("Sách trong danh mục", len(filtered_df))
    with col3:
        if 'price' in filtered_df.columns and filtered_df['price'].notna().any():
            avg_price = int(filtered_df['price'].mean())
            st.metric("Giá trung bình", f"{avg_price:,} VND")
    
    st.markdown("---")
    
    # Display books
    if len(filtered_df) > 0:
        st.subheader(f"📚 {len(filtered_df)} sách trong danh mục '{selected_category}'")
        
        # Pagination
        items_per_page = 12
        total_pages = (len(filtered_df) - 1) // items_per_page + 1
        
        if total_pages > 1:
            page = st.number_input("Trang", min_value=1, max_value=total_pages, value=1)
            start_idx = (page - 1) * items_per_page
            end_idx = start_idx + items_per_page
            page_df = filtered_df.iloc[start_idx:end_idx]
        else:
            page_df = filtered_df
        
        # Display books in grid
        cols = st.columns(4)
        for idx, (_, book) in enumerate(page_df.iterrows()):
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
                    
                    # Price
                    if 'price' in book.index and pd.notna(book.get('price')):
                        st.markdown(f"💰 **{int(book['price']):,} VND**")
                    
                    # Button to view details
                    book_id = book.get('id', idx)
                    if st.button(f"Xem chi tiết", key=f"cat_{book_id}_{idx}", use_container_width=True):
                        st.session_state.selected_book_id = book_id
                        st.switch_page("pages/2_📖_Chi_Tiết_Sản_Phẩm.py")
                    
                    st.markdown("---")
    else:
        st.warning(f"Không có sách nào trong danh mục '{selected_category}'.")
else:
    st.warning("Dữ liệu không có cột 'category'. Không thể lọc theo danh mục.")
    
    # Show all books
    st.subheader("Tất cả sách")
    cols = st.columns(4)
    for idx, (_, book) in enumerate(st.session_state.books_df.head(20).iterrows()):
        col = cols[idx % 4]
        
        with col:
            with st.container():
                if 'cover_image' in book.index and pd.notna(book.get('cover_image')):
                    try:
                        st.image(book['cover_image'], use_container_width=True)
                    except:
                        st.image("https://via.placeholder.com/200x300?text=No+Image", use_container_width=True)
                else:
                    st.image("https://via.placeholder.com/200x300?text=No+Image", use_container_width=True)
                
                title = book.get('title', 'N/A')
                st.markdown(f"**{title[:50]}...**" if len(str(title)) > 50 else f"**{title}**")
                
                if 'author' in book.index and pd.notna(book.get('author')):
                    st.caption(f"👤 {book['author']}")
                
                if 'price' in book.index and pd.notna(book.get('price')):
                    st.markdown(f"💰 **{int(book['price']):,} VND**")
                
                book_id = book.get('id', idx)
                if st.button(f"Xem chi tiết", key=f"all_{book_id}_{idx}", use_container_width=True):
                    st.session_state.selected_book_id = book_id
                    st.switch_page("pages/2_📖_Chi_Tiết_Sản_Phẩm.py")
                
                st.markdown("---")

