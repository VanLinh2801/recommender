"""
Utility functions cho Streamlit app
"""
import streamlit as st
from recommend.user_history import UserHistory
import uuid

# Initialize user history
@st.cache_resource
def get_user_history():
    """Get or create UserHistory instance"""
    return UserHistory()

def get_or_create_user_id():
    """
    Lấy hoặc tạo user_id cho session hiện tại
    Sử dụng session_state để lưu user_id
    """
    if 'user_id' not in st.session_state:
        # Tạo user_id mới dựa trên session_id của Streamlit
        # Hoặc có thể dùng cookie/authentication
        st.session_state.user_id = f"user_{uuid.uuid4().hex[:8]}"
    
    return st.session_state.user_id

def track_interaction(book_id: str, interaction_type: str, metadata: dict = None):
    """
    Track một tương tác của người dùng
    
    Args:
        book_id: ID của sách
        interaction_type: Loại tương tác (view, click, favorite, cart_add, cart_remove)
        metadata: Thông tin bổ sung
    """
    try:
        user_id = get_or_create_user_id()
        user_history = get_user_history()
        user_history.log_interaction(user_id, book_id, interaction_type, metadata)
    except Exception as e:
        # Silent fail - không làm gián đoạn UI
        st.error(f"Error tracking interaction: {e}")

