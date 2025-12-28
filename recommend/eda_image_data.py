"""
Exploratory Data Analysis (EDA) cho dữ liệu ảnh bìa sách
Phân tích URL patterns, domain distribution, file formats, và các thống kê khác
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any
from urllib.parse import urlparse
import logging

# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "embedding" / "book_images_list.csv"
BOOKS_FILE = BASE_DIR.parent / "data" / "processed" / "books_clean.parquet"
OUTPUT_DIR = BASE_DIR / "visualize" / "images"

# Tạo thư mục output
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình matplotlib
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
sns.set_style("whitegrid")
sns.set_palette("husl")


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_image_data(csv_file: Path) -> pd.DataFrame:
    """Load dữ liệu ảnh bìa từ CSV"""
    logger.info(f"Đang đọc dữ liệu ảnh từ {csv_file}")
    df = pd.read_csv(csv_file)
    logger.info(f"✓ Đã đọc {len(df)} records")
    return df


def load_books_data(parquet_file: Path) -> pd.DataFrame:
    """Load thông tin sách để merge"""
    logger.info(f"Đang đọc thông tin sách từ {parquet_file}")
    df = pd.read_parquet(parquet_file, engine='pyarrow')
    logger.info(f"✓ Đã đọc {len(df)} cuốn sách")
    return df


def merge_data(image_df: pd.DataFrame, books_df: pd.DataFrame) -> pd.DataFrame:
    """Merge dữ liệu ảnh với thông tin sách"""
    logger.info("Đang merge dữ liệu...")
    df = image_df.merge(
        books_df[['id', 'tiêu đề', 'thể loại']],
        left_on='book_id',
        right_on='id',
        how='left'
    )
    logger.info(f"✓ Đã merge {len(df)} records")
    return df


# ============================================================
# 2. EXTRACT URL FEATURES
# ============================================================

def extract_url_features(df: pd.DataFrame) -> pd.DataFrame:
    """Trích xuất các đặc trưng từ URL"""
    logger.info("Trích xuất đặc trưng từ URL...")
    
    df = df.copy()
    
    # Parse URL
    df['url_parsed'] = df['cover_image'].apply(lambda x: urlparse(x) if pd.notna(x) else None)
    
    # Domain
    df['domain'] = df['url_parsed'].apply(lambda x: x.netloc if x else None)
    
    # Path
    df['path'] = df['url_parsed'].apply(lambda x: x.path if x else None)
    
    # File extension
    df['file_extension'] = df['path'].apply(
        lambda x: Path(x).suffix.lower() if x and pd.notna(x) else None
    )
    
    # URL length
    df['url_length'] = df['cover_image'].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
    
    # Path depth (số cấp thư mục)
    df['path_depth'] = df['path'].apply(
        lambda x: len([p for p in x.split('/') if p]) if x and pd.notna(x) else 0
    )
    
    # Extract ISBN từ URL (nếu có)
    df['isbn_in_url'] = df['cover_image'].apply(
        lambda x: re.search(r'/(\d{13})/', str(x)) if pd.notna(x) else None
    )
    df['has_isbn'] = df['isbn_in_url'].notna()
    
    # Extract filename
    df['filename'] = df['path'].apply(
        lambda x: Path(x).name if x and pd.notna(x) else None
    )
    
    # Filename length
    df['filename_length'] = df['filename'].apply(
        lambda x: len(str(x)) if x and pd.notna(x) else 0
    )
    
    logger.info("✓ Đã trích xuất đặc trưng từ URL")
    return df


# ============================================================
# 3. CALCULATE STATISTICS
# ============================================================

def calculate_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Tính toán các thống kê"""
    logger.info("Tính toán thống kê...")
    
    stats = {
        'total_images': len(df),
        'unique_domains': df['domain'].nunique(),
        'unique_extensions': df['file_extension'].nunique(),
        'url_length_mean': df['url_length'].mean(),
        'url_length_median': df['url_length'].median(),
        'url_length_std': df['url_length'].std(),
        'url_length_min': df['url_length'].min(),
        'url_length_max': df['url_length'].max(),
        'path_depth_mean': df['path_depth'].mean(),
        'path_depth_median': df['path_depth'].median(),
        'has_isbn_count': df['has_isbn'].sum(),
        'has_isbn_percentage': (df['has_isbn'].sum() / len(df)) * 100,
    }
    
    logger.info("✓ Đã tính toán thống kê")
    return stats


# ============================================================
# 4. ANALYZE DISTRIBUTIONS
# ============================================================

def analyze_domain_distribution(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Phân tích phân phối domain"""
    logger.info(f"Phân tích phân phối domain (top {top_n})...")
    
    domain_counts = df['domain'].value_counts().head(top_n)
    domain_df = pd.DataFrame({
        'domain': domain_counts.index,
        'count': domain_counts.values,
        'percentage': (domain_counts.values / len(df)) * 100
    })
    
    logger.info(f"✓ Đã phân tích {len(domain_df)} domains")
    return domain_df


def analyze_extension_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Phân tích phân phối file extension"""
    logger.info("Phân tích phân phối file extension...")
    
    ext_counts = df['file_extension'].value_counts()
    ext_df = pd.DataFrame({
        'extension': ext_counts.index,
        'count': ext_counts.values,
        'percentage': (ext_counts.values / len(df)) * 100
    })
    
    logger.info(f"✓ Đã phân tích {len(ext_df)} extensions")
    return ext_df


def analyze_category_with_images(df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Phân tích thể loại có ảnh"""
    logger.info(f"Phân tích thể loại có ảnh (top {top_n})...")
    
    if 'thể loại' not in df.columns:
        return pd.DataFrame()
    
    category_counts = df['thể loại'].value_counts().head(top_n)
    category_df = pd.DataFrame({
        'thể loại': category_counts.index,
        'count': category_counts.values,
        'percentage': (category_counts.values / len(df)) * 100
    })
    
    logger.info(f"✓ Đã phân tích {len(category_df)} thể loại")
    return category_df


# ============================================================
# 5. VISUALIZATIONS
# ============================================================

def plot_domain_distribution(domain_df: pd.DataFrame, output_file: Path, top_n: int = 20):
    """Vẽ biểu đồ phân phối domain"""
    if domain_df.empty:
        return
    
    logger.info(f"Vẽ biểu đồ phân phối domain (top {top_n})...")
    
    plt.figure(figsize=(14, 8))
    top_domains = domain_df.head(top_n)
    
    bars = plt.barh(range(len(top_domains)), top_domains['count'].values)
    plt.yticks(range(len(top_domains)), top_domains['domain'].values)
    plt.xlabel('Số lượng ảnh', fontsize=12)
    plt.ylabel('Domain', fontsize=12)
    plt.title(f'Phân phối Domain của Ảnh Bìa (Top {top_n})', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Thêm số lượng trên mỗi bar
    for i, (idx, row) in enumerate(top_domains.iterrows()):
        plt.text(row['count'] + 10, i, f"{int(row['count'])} ({row['percentage']:.1f}%)",
                va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Đã lưu: {output_file}")


def plot_extension_distribution(ext_df: pd.DataFrame, output_file: Path):
    """Vẽ biểu đồ phân phối file extension"""
    if ext_df.empty:
        return
    
    logger.info("Vẽ biểu đồ phân phối file extension...")
    
    plt.figure(figsize=(10, 6))
    
    bars = plt.bar(range(len(ext_df)), ext_df['count'].values, color=sns.color_palette("husl", len(ext_df)))
    plt.xticks(range(len(ext_df)), ext_df['extension'].values, rotation=45, ha='right')
    plt.xlabel('File Extension', fontsize=12)
    plt.ylabel('Số lượng', fontsize=12)
    plt.title('Phân phối File Extension của Ảnh Bìa', fontsize=14, fontweight='bold')
    
    # Thêm số lượng trên mỗi bar
    for i, (idx, row) in enumerate(ext_df.iterrows()):
        plt.text(i, row['count'] + 20, f"{int(row['count'])}\n({row['percentage']:.1f}%)",
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Đã lưu: {output_file}")


def plot_url_length_distribution(df: pd.DataFrame, output_file: Path):
    """Vẽ biểu đồ phân phối độ dài URL"""
    logger.info("Vẽ biểu đồ phân phối độ dài URL...")
    
    plt.figure(figsize=(12, 6))
    
    plt.hist(df['url_length'], bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(df['url_length'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["url_length"].mean():.1f}')
    plt.axvline(df['url_length'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["url_length"].median():.1f}')
    
    plt.xlabel('Độ dài URL (ký tự)', fontsize=12)
    plt.ylabel('Tần suất', fontsize=12)
    plt.title('Phân phối Độ dài URL của Ảnh Bìa', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Đã lưu: {output_file}")


def plot_path_depth_distribution(df: pd.DataFrame, output_file: Path):
    """Vẽ biểu đồ phân phối độ sâu path"""
    logger.info("Vẽ biểu đồ phân phối độ sâu path...")
    
    plt.figure(figsize=(10, 6))
    
    depth_counts = df['path_depth'].value_counts().sort_index()
    plt.bar(depth_counts.index, depth_counts.values, edgecolor='black', alpha=0.7)
    
    plt.xlabel('Độ sâu Path (số cấp thư mục)', fontsize=12)
    plt.ylabel('Số lượng', fontsize=12)
    plt.title('Phân phối Độ sâu Path của URL Ảnh Bìa', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Thêm số lượng trên mỗi bar
    for depth, count in depth_counts.items():
        plt.text(depth, count + 10, str(count), ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Đã lưu: {output_file}")


def plot_category_distribution(category_df: pd.DataFrame, output_file: Path, top_n: int = 15):
    """Vẽ biểu đồ phân phối thể loại"""
    if category_df.empty:
        return
    
    logger.info(f"Vẽ biểu đồ phân phối thể loại (top {top_n})...")
    
    plt.figure(figsize=(14, 8))
    top_categories = category_df.head(top_n)
    
    bars = plt.barh(range(len(top_categories)), top_categories['count'].values)
    plt.yticks(range(len(top_categories)), top_categories['thể loại'].values)
    plt.xlabel('Số lượng ảnh', fontsize=12)
    plt.ylabel('Thể loại', fontsize=12)
    plt.title(f'Phân phối Thể loại có Ảnh Bìa (Top {top_n})', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Thêm số lượng trên mỗi bar
    for i, (idx, row) in enumerate(top_categories.iterrows()):
        plt.text(row['count'] + 5, i, f"{int(row['count'])} ({row['percentage']:.1f}%)",
                va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Đã lưu: {output_file}")


def plot_isbn_analysis(df: pd.DataFrame, output_file: Path):
    """Vẽ biểu đồ phân tích ISBN trong URL"""
    logger.info("Vẽ biểu đồ phân tích ISBN...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Pie chart
    isbn_counts = df['has_isbn'].value_counts()
    
    # Tạo labels và colors dựa trên data thực tế
    labels_list = []
    values_list = []
    colors_list = []
    
    if True in isbn_counts.index:
        labels_list.append('Có ISBN')
        values_list.append(isbn_counts[True])
        colors_list.append('#66b3ff')
    
    if False in isbn_counts.index:
        labels_list.append('Không có ISBN')
        values_list.append(isbn_counts[False])
        colors_list.append('#ff9999')
    
    if len(values_list) > 0:
        ax1.pie(values_list, labels=labels_list, autopct='%1.1f%%', colors=colors_list, startangle=90)
        ax1.set_title('Tỷ lệ URL có ISBN', fontsize=12, fontweight='bold')
        
        # Bar chart với số lượng
        ax2.bar(labels_list, values_list, color=colors_list, edgecolor='black', alpha=0.7)
        ax2.set_ylabel('Số lượng', fontsize=12)
        ax2.set_title('Số lượng URL có/không có ISBN', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Thêm số lượng trên mỗi bar
        for i, (label, count) in enumerate(zip(labels_list, values_list)):
            ax2.text(i, count + 20, str(count), ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"✓ Đã lưu: {output_file}")


# ============================================================
# 6. SAVE RESULTS
# ============================================================

def save_statistics(stats: Dict[str, Any], output_file: Path):
    """Lưu thống kê ra file"""
    logger.info(f"Lưu thống kê vào {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("THỐNG KÊ ẢNH BÌA SÁCH\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("TỔNG QUAN:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Tổng số ảnh: {stats['total_images']:,}\n")
        f.write(f"Số domain duy nhất: {stats['unique_domains']}\n")
        f.write(f"Số extension duy nhất: {stats['unique_extensions']}\n\n")
        
        f.write("ĐỘ DÀI URL:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Trung bình: {stats['url_length_mean']:.2f} ký tự\n")
        f.write(f"Median: {stats['url_length_median']:.2f} ký tự\n")
        f.write(f"Độ lệch chuẩn: {stats['url_length_std']:.2f} ký tự\n")
        f.write(f"Min: {stats['url_length_min']} ký tự\n")
        f.write(f"Max: {stats['url_length_max']} ký tự\n\n")
        
        f.write("ĐỘ SÂU PATH:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Trung bình: {stats['path_depth_mean']:.2f} cấp\n")
        f.write(f"Median: {stats['path_depth_median']:.2f} cấp\n\n")
        
        f.write("ISBN TRONG URL:\n")
        f.write("-" * 80 + "\n")
        f.write(f"Số URL có ISBN: {stats['has_isbn_count']:,} ({stats['has_isbn_percentage']:.2f}%)\n")
        f.write(f"Số URL không có ISBN: {stats['total_images'] - stats['has_isbn_count']:,} ({100 - stats['has_isbn_percentage']:.2f}%)\n")
    
    logger.info(f"✓ Đã lưu thống kê")


def save_domain_distribution(domain_df: pd.DataFrame, output_file: Path):
    """Lưu phân phối domain ra file"""
    if domain_df.empty:
        return
    logger.info(f"Lưu phân phối domain vào {output_file}")
    domain_df.to_csv(output_file, index=False, encoding='utf-8')


def save_extension_distribution(ext_df: pd.DataFrame, output_file: Path):
    """Lưu phân phối extension ra file"""
    if ext_df.empty:
        return
    logger.info(f"Lưu phân phối extension vào {output_file}")
    ext_df.to_csv(output_file, index=False, encoding='utf-8')


def save_category_distribution(category_df: pd.DataFrame, output_file: Path):
    """Lưu phân phối thể loại ra file"""
    if category_df.empty:
        return
    logger.info(f"Lưu phân phối thể loại vào {output_file}")
    category_df.to_csv(output_file, index=False, encoding='utf-8')


# ============================================================
# 7. MAIN FUNCTION
# ============================================================

def main():
    """Hàm main để chạy toàn bộ EDA"""
    try:
        logger.info("=" * 80)
        logger.info("BẮT ĐẦU EDA - IMAGE DATA")
        logger.info("=" * 80)
        
        # 1. Load data
        image_df = load_image_data(INPUT_FILE)
        books_df = load_books_data(BOOKS_FILE)
        df = merge_data(image_df, books_df)
        
        # 2. Extract URL features
        df = extract_url_features(df)
        
        # 3. Calculate statistics
        stats = calculate_statistics(df)
        
        # 4. Analyze distributions
        domain_df = analyze_domain_distribution(df, top_n=20)
        ext_df = analyze_extension_distribution(df)
        category_df = analyze_category_with_images(df, top_n=20)
        
        # 5. Create visualizations
        plot_domain_distribution(domain_df, OUTPUT_DIR / 'domain_distribution.png', top_n=20)
        plot_extension_distribution(ext_df, OUTPUT_DIR / 'extension_distribution.png')
        plot_url_length_distribution(df, OUTPUT_DIR / 'url_length_distribution.png')
        plot_path_depth_distribution(df, OUTPUT_DIR / 'path_depth_distribution.png')
        plot_isbn_analysis(df, OUTPUT_DIR / 'isbn_analysis.png')
        if not category_df.empty:
            plot_category_distribution(category_df, OUTPUT_DIR / 'category_distribution.png', top_n=15)
        
        # 6. Save statistics
        save_statistics(stats, OUTPUT_DIR / 'statistics.txt')
        save_domain_distribution(domain_df, OUTPUT_DIR / 'domain_distribution.csv')
        save_extension_distribution(ext_df, OUTPUT_DIR / 'extension_distribution.csv')
        if not category_df.empty:
            save_category_distribution(category_df, OUTPUT_DIR / 'category_distribution.csv')
        
        # 7. Save DataFrame với metrics
        df[['book_id', 'domain', 'file_extension', 'url_length', 'path_depth', 'has_isbn']].to_csv(
            OUTPUT_DIR / 'image_metrics.csv', index=False, encoding='utf-8'
        )
        
        logger.info("=" * 80)
        logger.info("HOÀN THÀNH EDA - IMAGE DATA")
        logger.info(f"Tất cả kết quả đã được lưu vào: {OUTPUT_DIR}")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Lỗi: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

