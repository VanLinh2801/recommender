"""
Exploratory Data Analysis (EDA) nâng cao cho dữ liệu embedding_text
Thực hiện các phân tích thống kê và visualization
"""

import json
import pandas as pd
import numpy as np
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any
import logging

# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import matplotlib.font_manager as fm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
# Data folder is at project root, not in recommend folder
INPUT_FILE = BASE_DIR.parent / "data" / "processed" / "books_embedding_text.jsonl"
BOOKS_FILE = BASE_DIR.parent / "data" / "processed" / "books_clean.parquet"
# Visualize folder is now inside recommend folder, tách riêng text và images
OUTPUT_DIR = BASE_DIR / "visualize" / "text"

# Tạo thư mục output
OUTPUT_DIR.mkdir(exist_ok=True)

# Cấu hình matplotlib
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")
sns.set_palette("husl")

# Cấu hình font cho tiếng Việt (sử dụng font mặc định của hệ thống)
try:
    # Thử các font phổ biến cho tiếng Việt trên Windows
    font_paths = [
        'C:/Windows/Fonts/arial.ttf',
        'C:/Windows/Fonts/times.ttf',
        'C:/Windows/Fonts/calibri.ttf',
    ]
    vietnamese_font = None
    for font_path in font_paths:
        if Path(font_path).exists():
            vietnamese_font = font_path
            break
except:
    vietnamese_font = None

# Stopwords tiếng Việt (các từ phổ biến không mang nhiều ý nghĩa)
VIETNAMESE_STOPWORDS = {
    'của', 'và', 'là', 'có', 'được', 'trong', 'với', 'cho', 'từ', 'về',
    'các', 'một', 'những', 'này', 'đó', 'sẽ', 'đã', 'đến', 'theo', 'như',
    'để', 'nếu', 'khi', 'mà', 'nên', 'vì', 'hoặc', 'cũng', 'rất', 'nhiều',
    'cuốn', 'sách', 'thuộc', 'thể', 'loại', 'nội', 'dung', 'chính', 'tập', 'trung',
    'vào', 'đề', 'cập', 'đến', 'chủ', 'kiến', 'thức', 'liên', 'quan', 'được',
    'trình', 'bày', 'trong', 'sách', 'của', 'bạn', 'có', 'thể', 'là', 'một',
    'những', 'các', 'đã', 'được', 'sẽ', 'để', 'với', 'cho', 'từ', 'về'
}


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_embedding_data(file_path: Path) -> pd.DataFrame:
    """Đọc file JSONL chứa embedding_text"""
    logger.info(f"Đang đọc dữ liệu từ {file_path}")
    
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    df = pd.DataFrame(data)
    logger.info(f"Đã đọc {len(df)} records")
    return df


def load_books_data(file_path: Path) -> pd.DataFrame:
    """Đọc file parquet chứa thông tin sách (để lấy category)"""
    logger.info(f"Đang đọc thông tin sách từ {file_path}")
    
    try:
        df = pd.read_parquet(file_path, engine='pyarrow')
        logger.info(f"Đã đọc {len(df)} cuốn sách")
        return df
    except Exception as e:
        logger.warning(f"Không thể đọc file books: {e}")
        return pd.DataFrame()


def merge_data(embedding_df: pd.DataFrame, books_df: pd.DataFrame) -> pd.DataFrame:
    """Merge embedding data với books data để có thêm category"""
    if books_df.empty or 'thể loại' not in books_df.columns:
        logger.warning("Không có dữ liệu category, chỉ sử dụng embedding data")
        return embedding_df
    
    # Merge trên book_id
    merged = embedding_df.merge(
        books_df[['id', 'thể loại']],
        left_on='book_id',
        right_on='id',
        how='left'
    )
    
    # Xóa cột id trùng
    if 'id' in merged.columns:
        merged = merged.drop('id', axis=1)
    
    return merged


# ============================================================
# 2. TEXT PROCESSING
# ============================================================

def extract_words(text: str) -> List[str]:
    """Trích xuất các từ từ text (loại bỏ dấu câu, số)"""
    if not text or pd.isna(text):
        return []
    
    # Tách từ (giữ lại chữ cái và dấu tiếng Việt)
    words = re.findall(r'\b[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđa-z]+\b', 
                      text.lower())
    
    # Loại bỏ stopwords
    words = [w for w in words if w not in VIETNAMESE_STOPWORDS and len(w) > 2]
    
    return words


def extract_ngrams(text: str, n: int = 2) -> List[str]:
    """Trích xuất n-grams từ text"""
    words = extract_words(text)
    if len(words) < n:
        return []
    
    ngrams = []
    for i in range(len(words) - n + 1):
        ngram = ' '.join(words[i:i+n])
        ngrams.append(ngram)
    
    return ngrams


# ============================================================
# 3. STATISTICAL ANALYSIS
# ============================================================

def calculate_text_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Tính toán các thống kê về text"""
    logger.info("Tính toán thống kê text...")
    
    # Độ dài text (số ký tự)
    df['text_length'] = df['embedding_text'].str.len()
    
    # Số từ
    df['word_count'] = df['embedding_text'].apply(
        lambda x: len(extract_words(str(x))) if pd.notna(x) else 0
    )
    
    # Số câu (ước tính bằng số dấu chấm)
    df['sentence_count'] = df['embedding_text'].apply(
        lambda x: len(re.findall(r'[.!?]+', str(x))) if pd.notna(x) else 0
    )
    
    stats = {
        'total_books': len(df),
        'text_length': {
            'mean': df['text_length'].mean(),
            'median': df['text_length'].median(),
            'std': df['text_length'].std(),
            'min': df['text_length'].min(),
            'max': df['text_length'].max(),
            'q25': df['text_length'].quantile(0.25),
            'q75': df['text_length'].quantile(0.75),
        },
        'word_count': {
            'mean': df['word_count'].mean(),
            'median': df['word_count'].median(),
            'std': df['word_count'].std(),
            'min': df['word_count'].min(),
            'max': df['word_count'].max(),
            'q25': df['word_count'].quantile(0.25),
            'q75': df['word_count'].quantile(0.75),
        },
        'sentence_count': {
            'mean': df['sentence_count'].mean(),
            'median': df['sentence_count'].median(),
            'std': df['sentence_count'].std(),
            'min': df['sentence_count'].min(),
            'max': df['sentence_count'].max(),
        }
    }
    
    return stats, df


def analyze_word_frequency(df: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """Phân tích tần suất từ"""
    logger.info("Phân tích tần suất từ...")
    
    all_words = []
    for text in df['embedding_text']:
        words = extract_words(str(text))
        all_words.extend(words)
    
    word_freq = Counter(all_words)
    
    # Tạo DataFrame
    freq_df = pd.DataFrame(
        word_freq.most_common(top_n),
        columns=['word', 'frequency']
    )
    
    return freq_df


def analyze_ngrams(df: pd.DataFrame, n: int = 2, top_n: int = 30) -> pd.DataFrame:
    """Phân tích n-grams"""
    logger.info(f"Phân tích {n}-grams...")
    
    all_ngrams = []
    for text in df['embedding_text']:
        ngrams = extract_ngrams(str(text), n)
        all_ngrams.extend(ngrams)
    
    ngram_freq = Counter(all_ngrams)
    
    # Tạo DataFrame
    ngram_df = pd.DataFrame(
        ngram_freq.most_common(top_n),
        columns=[f'{n}gram', 'frequency']
    )
    
    return ngram_df


def analyze_category_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Phân tích phân phối thể loại"""
    logger.info("Phân tích phân phối thể loại...")
    
    if 'thể loại' not in df.columns:
        logger.warning("Không có cột thể loại")
        return pd.DataFrame()
    
    category_counts = df['thể loại'].value_counts().reset_index()
    category_counts.columns = ['category', 'count']
    category_counts['percentage'] = (category_counts['count'] / len(df) * 100).round(2)
    
    return category_counts


# ============================================================
# 4. VISUALIZATIONS
# ============================================================

def plot_text_length_distribution(df: pd.DataFrame):
    """Vẽ biểu đồ phân phối độ dài text"""
    logger.info("Vẽ biểu đồ phân phối độ dài text...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Histogram
    axes[0, 0].hist(df['text_length'], bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].set_title('Phân phối độ dài text (số ký tự)', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Số ký tự')
    axes[0, 0].set_ylabel('Số lượng sách')
    axes[0, 0].axvline(df['text_length'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df["text_length"].mean():.0f}')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Box plot
    axes[0, 1].boxplot(df['text_length'], vert=True)
    axes[0, 1].set_title('Box plot độ dài text', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Số ký tự')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Histogram word count
    axes[1, 0].hist(df['word_count'], bins=50, edgecolor='black', alpha=0.7, color='green')
    axes[1, 0].set_title('Phân phối số từ', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Số từ')
    axes[1, 0].set_ylabel('Số lượng sách')
    axes[1, 0].axvline(df['word_count'].mean(), color='red', linestyle='--',
                       label=f'Mean: {df["word_count"].mean():.0f}')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Histogram sentence count
    axes[1, 1].hist(df['sentence_count'], bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[1, 1].set_title('Phân phối số câu', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Số câu')
    axes[1, 1].set_ylabel('Số lượng sách')
    axes[1, 1].axvline(df['sentence_count'].mean(), color='red', linestyle='--',
                       label=f'Mean: {df["sentence_count"].mean():.1f}')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'text_length_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu: {OUTPUT_DIR / 'text_length_distribution.png'}")


def plot_word_frequency(freq_df: pd.DataFrame, top_n: int = 30):
    """Vẽ biểu đồ tần suất từ"""
    logger.info("Vẽ biểu đồ tần suất từ...")
    
    top_words = freq_df.head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(top_words)), top_words['frequency'], color='steelblue')
    ax.set_yticks(range(len(top_words)))
    ax.set_yticklabels(top_words['word'])
    ax.invert_yaxis()
    ax.set_xlabel('Tần suất', fontsize=12)
    ax.set_title(f'Top {top_n} từ xuất hiện nhiều nhất', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Thêm giá trị trên mỗi bar
    for i, (idx, row) in enumerate(top_words.iterrows()):
        ax.text(row['frequency'] + 10, i, f"{int(row['frequency'])}", 
                va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'word_frequency.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu: {OUTPUT_DIR / 'word_frequency.png'}")


def plot_ngrams(ngram_df: pd.DataFrame, n: int = 2, top_n: int = 20):
    """Vẽ biểu đồ n-grams"""
    logger.info(f"Vẽ biểu đồ {n}-grams...")
    
    top_ngrams = ngram_df.head(top_n)
    col_name = f'{n}gram'
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(top_ngrams)), top_ngrams['frequency'], color='coral')
    ax.set_yticks(range(len(top_ngrams)))
    ax.set_yticklabels(top_ngrams[col_name], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Tần suất', fontsize=12)
    ax.set_title(f'Top {top_n} {n}-grams xuất hiện nhiều nhất', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Thêm giá trị trên mỗi bar
    for i, (idx, row) in enumerate(top_ngrams.iterrows()):
        ax.text(row['frequency'] + 1, i, f"{int(row['frequency'])}", 
                va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f'{n}grams_frequency.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu: {OUTPUT_DIR / f'{n}grams_frequency.png'}")


def plot_category_distribution(category_df: pd.DataFrame, top_n: int = 15):
    """Vẽ biểu đồ phân phối thể loại"""
    logger.info("Vẽ biểu đồ phân phối thể loại...")
    
    if category_df.empty:
        logger.warning("Không có dữ liệu category để vẽ")
        return
    
    top_categories = category_df.head(top_n)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Bar chart
    axes[0].barh(range(len(top_categories)), top_categories['count'], color='teal')
    axes[0].set_yticks(range(len(top_categories)))
    axes[0].set_yticklabels(top_categories['category'])
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Số lượng sách', fontsize=12)
    axes[0].set_title(f'Top {top_n} thể loại phổ biến', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='x')
    
    # Pie chart
    axes[1].pie(top_categories['count'], labels=top_categories['category'], 
                autopct='%1.1f%%', startangle=90)
    axes[1].set_title('Phân phối thể loại (Pie Chart)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'category_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu: {OUTPUT_DIR / 'category_distribution.png'}")


def create_wordcloud(df: pd.DataFrame):
    """Tạo word cloud"""
    logger.info("Tạo word cloud...")
    
    # Kết hợp tất cả text
    all_text = ' '.join(df['embedding_text'].astype(str))
    
    # Tạo word cloud
    wordcloud = WordCloud(
        width=1200,
        height=800,
        background_color='white',
        max_words=200,
        colormap='viridis',
        font_path=vietnamese_font,
        relative_scaling=0.5,
        collocations=False
    ).generate(all_text)
    
    # Vẽ - sử dụng to_image() để tránh lỗi version conflict
    plt.figure(figsize=(15, 10))
    plt.imshow(wordcloud.to_image(), interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud - Từ khóa phổ biến trong embedding_text', 
              fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'wordcloud.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu: {OUTPUT_DIR / 'wordcloud.png'}")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Vẽ heatmap correlation giữa các metrics"""
    logger.info("Vẽ correlation heatmap...")
    
    # Tính correlation
    numeric_cols = ['text_length', 'word_count', 'sentence_count']
    corr_data = df[numeric_cols].corr()
    
    # Vẽ heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_data, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Correlation Matrix - Các metrics text', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Đã lưu: {OUTPUT_DIR / 'correlation_heatmap.png'}")


# ============================================================
# 5. SAVE STATISTICS
# ============================================================

def save_statistics(stats: Dict[str, Any], output_file: Path):
    """Lưu thống kê ra file text"""
    logger.info(f"Lưu thống kê vào {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("THỐNG KÊ MÔ TẢ - EMBEDDING TEXT DATA\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Tổng số sách: {stats['total_books']}\n\n")
        
        f.write("ĐỘ DÀI TEXT (số ký tự):\n")
        f.write("-" * 80 + "\n")
        for key, value in stats['text_length'].items():
            f.write(f"  {key.upper()}: {value:.2f}\n")
        
        f.write("\nSỐ TỪ:\n")
        f.write("-" * 80 + "\n")
        for key, value in stats['word_count'].items():
            f.write(f"  {key.upper()}: {value:.2f}\n")
        
        f.write("\nSỐ CÂU:\n")
        f.write("-" * 80 + "\n")
        for key, value in stats['sentence_count'].items():
            f.write(f"  {key.upper()}: {value:.2f}\n")
        
        f.write("\n" + "=" * 80 + "\n")


def save_word_frequency(freq_df: pd.DataFrame, output_file: Path):
    """Lưu tần suất từ ra file"""
    logger.info(f"Lưu tần suất từ vào {output_file}")
    freq_df.to_csv(output_file, index=False, encoding='utf-8')


def save_ngrams(ngram_df: pd.DataFrame, n: int, output_file: Path):
    """Lưu n-grams ra file"""
    logger.info(f"Lưu {n}-grams vào {output_file}")
    ngram_df.to_csv(output_file, index=False, encoding='utf-8')


def save_category_distribution(category_df: pd.DataFrame, output_file: Path):
    """Lưu phân phối thể loại ra file"""
    if category_df.empty:
        return
    logger.info(f"Lưu phân phối thể loại vào {output_file}")
    category_df.to_csv(output_file, index=False, encoding='utf-8')


# ============================================================
# 6. MAIN FUNCTION
# ============================================================

def main():
    """Hàm main để chạy toàn bộ EDA"""
    try:
        logger.info("=" * 80)
        logger.info("BẮT ĐẦU EDA - EMBEDDING TEXT DATA")
        logger.info("=" * 80)
        
        # 1. Load data
        embedding_df = load_embedding_data(INPUT_FILE)
        books_df = load_books_data(BOOKS_FILE)
        df = merge_data(embedding_df, books_df)
        
        # 2. Tính toán thống kê
        stats, df = calculate_text_statistics(df)
        
        # 3. Phân tích từ vựng
        word_freq_df = analyze_word_frequency(df, top_n=50)
        bigrams_df = analyze_ngrams(df, n=2, top_n=30)
        trigrams_df = analyze_ngrams(df, n=3, top_n=30)
        
        # 4. Phân tích thể loại
        category_df = analyze_category_distribution(df)
        
        # 5. Tạo visualizations
        plot_text_length_distribution(df)
        plot_word_frequency(word_freq_df, top_n=30)
        plot_ngrams(bigrams_df, n=2, top_n=20)
        plot_ngrams(trigrams_df, n=3, top_n=20)
        if not category_df.empty:
            plot_category_distribution(category_df, top_n=15)
        create_wordcloud(df)
        plot_correlation_heatmap(df)
        
        # 6. Lưu thống kê
        save_statistics(stats, OUTPUT_DIR / 'statistics.txt')
        save_word_frequency(word_freq_df, OUTPUT_DIR / 'word_frequency.csv')
        save_ngrams(bigrams_df, n=2, output_file=OUTPUT_DIR / 'bigrams.csv')
        save_ngrams(trigrams_df, n=3, output_file=OUTPUT_DIR / 'trigrams.csv')
        save_category_distribution(category_df, OUTPUT_DIR / 'category_distribution.csv')
        
        # 7. Lưu DataFrame với metrics
        df[['book_id', 'text_length', 'word_count', 'sentence_count']].to_csv(
            OUTPUT_DIR / 'text_metrics.csv', index=False, encoding='utf-8'
        )
        
        logger.info("=" * 80)
        logger.info("HOÀN THÀNH EDA")
        logger.info(f"Tất cả kết quả đã được lưu vào: {OUTPUT_DIR}")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Lỗi: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

