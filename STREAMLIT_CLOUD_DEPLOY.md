# Hướng dẫn Deploy lên Streamlit Cloud

## ✅ Đã hoàn thành

1. ✅ **2454 embeddings** đã được upload lên Qdrant Cloud
2. ✅ Collection `books` đã được tạo và sẵn sàng sử dụng
3. ✅ Code đã được cấu hình để tự động sử dụng Qdrant Cloud

## 🚀 Bước deploy

### 1. Cấu hình Streamlit Cloud Secrets

1. Vào Streamlit Cloud dashboard: https://share.streamlit.io/
2. Chọn app của bạn (hoặc tạo mới)
3. Vào **Settings** > **Secrets**
4. Thêm 2 secrets sau:

```
QDRANT_URL=https://88d44470-14d0-446e-b3c1-b927dca28dce.us-east4-0.gcp.cloud.qdrant.io
QDRANT_API_KEY=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.5fwjplIQ5KvQOFrxxBwp9A6VpDtwtc8RZymhvZ1vo-E
```

### 2. Push code lên GitHub

```bash
git add .
git commit -m "Configure Qdrant Cloud"
git push
```

### 3. Deploy trên Streamlit Cloud

1. Vào Streamlit Cloud
2. Chọn repo và branch
3. Click **Deploy**
4. Đợi deploy hoàn tất

## 📝 Code tự động

Code sẽ tự động sử dụng Qdrant Cloud khi có environment variables:

```python
from recommend.vector_search import get_vector_search

# Tự động kết nối Qdrant Cloud từ env vars
search = get_vector_search()
results = search.search("sách khoa học", top_k=10)
```

## ✅ Kiểm tra sau khi deploy

1. Mở app trên Streamlit Cloud
2. Kiểm tra logs - nên thấy "Using Qdrant for vector search"
3. Test search functionality

## 🔒 Bảo mật

- ✅ API key đã được lưu trong Streamlit Secrets (an toàn)
- ✅ File `.qdrant_config.env` đã được thêm vào `.gitignore`
- ✅ Không commit credentials lên GitHub

## 📊 Thông tin Qdrant Cloud

- **URL**: `https://88d44470-14d0-446e-b3c1-b927dca28dce.us-east4-0.gcp.cloud.qdrant.io`
- **Collection**: `books`
- **Vectors**: 2454 embeddings
- **Vector size**: 1024 dimensions

## 🆘 Troubleshooting

**Lỗi: Qdrant connection failed**
- Kiểm tra Secrets trong Streamlit Cloud
- Đảm bảo URL và API key đúng

**Lỗi: Collection not found**
- Collection đã được tạo, không cần làm gì thêm
- Nếu cần, chạy lại: `python scripts/upload_to_qdrant_cloud.py`

**App chạy chậm**
- Qdrant Cloud có thể có latency
- Cân nhắc cache kết quả search với `@st.cache_data`

## 📚 Tài liệu thêm

- `docs/DEPLOY_STREAMLIT.md` - Hướng dẫn chi tiết
- `docs/QDRANT_CLOUD_SETUP.md` - Thông tin Qdrant Cloud

