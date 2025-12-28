"""
Streamlit App - Book Recommender
File chính - Navigation và cấu hình
"""
import streamlit as st

# Page config
st.set_page_config(
    page_title="Book Recommender",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Main navigation
st.title("📚 Hệ thống Đề xuất Sách")
st.markdown("---")
st.info("👈 Sử dụng sidebar để điều hướng giữa các trang")

# Sidebar navigation
st.sidebar.title("📚 Book Recommender")
st.sidebar.markdown("---")
st.sidebar.markdown("### 🧭 Điều hướng")
st.sidebar.markdown("""
- **🏠 Trang Chủ** - Sản phẩm đề xuất
- **📖 Chi Tiết Sản Phẩm** - Xem thông tin chi tiết
- **📂 Danh Mục** - Duyệt theo danh mục
- **📊 Dashboard** - Thống kê và metrics
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ Thông tin")
st.sidebar.markdown("""
Ứng dụng đề xuất sách sử dụng:
- Semantic Search
- Collaborative Filtering
- Hybrid Recommendation
""")
