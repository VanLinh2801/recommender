"""
Phase 1 - Data Cleaning for Book Recommendation System
Cleans and normalizes book data crawled from Fahasa
"""

import json
import pandas as pd
import re
from pathlib import Path
from typing import List, Dict, Any
from collections import Counter
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "books_clean.parquet"

# Key mapping: English -> Vietnamese
KEY_MAPPING = {
    'title': 'tiêu đề',
    'description': 'mô tả',
    'author': 'tác giả',
    'publisher': 'nhà xuất bản',
    'publish_year': 'năm xuất bản',
    'pages': 'số trang',
    'category': 'thể loại',
    'price': 'giá',
    'cover_image': 'ảnh bìa',
    'images': 'ảnh',
    'url': 'url'
}


def load_all_json_files(data_dir: Path) -> List[Dict[str, Any]]:
    """
    Load all JSON files from data directory
    
    Args:
        data_dir: Directory containing JSON files
        
    Returns:
        Combined list of all book dictionaries
    """
    logger.info(f"Loading JSON files from {data_dir}")
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    all_data = []
    json_files = list(data_dir.glob("*.json"))
    
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {data_dir}")
    
    logger.info(f"Found {len(json_files)} JSON files")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    all_data.extend(data)
                else:
                    all_data.append(data)
            logger.info(f"Loaded {len(data) if isinstance(data, list) else 1} items from {json_file.name}")
        except Exception as e:
            logger.warning(f"Error loading {json_file.name}: {e}")
    
    logger.info(f"Total items loaded: {len(all_data)}")
    return all_data


def remove_special_characters(text: str) -> str:
    """
    Remove special characters from text, keep only alphanumeric, Vietnamese characters, and basic punctuation
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    
    # Remove common unwanted patterns
    # Remove lines of dashes, underscores, equals, etc.
    text = re.sub(r'[-_=]{3,}', ' ', text)  # Remove 3+ consecutive dashes/underscores/equals
    text = re.sub(r'[/\\]{2,}', ' ', text)  # Remove 2+ consecutive slashes
    text = re.sub(r'[*]{2,}', ' ', text)    # Remove 2+ consecutive asterisks
    text = re.sub(r'[.]{3,}', ' ', text)    # Remove 3+ consecutive dots (but keep ...)
    
    # Remove standalone special characters that are not part of words
    text = re.sub(r'\s+[/\\]\s+', ' ', text)  # Remove standalone slashes with spaces
    text = re.sub(r'\s+[-_=]\s+', ' ', text)  # Remove standalone dashes/underscores with spaces
    
    # Keep Vietnamese characters, alphanumeric, spaces, and basic punctuation
    # Allow: letters, numbers, Vietnamese chars, spaces, and basic punctuation
    cleaned = re.sub(r'[^\w\s\u00C0-\u1EF9.,;:!?()\-"\'\u201C\u201D\u2018\u2019]', ' ', text, flags=re.UNICODE)
    
    # Remove multiple spaces
    cleaned = re.sub(r'\s+', ' ', cleaned)
    
    # Remove leading/trailing special characters from lines
    cleaned = re.sub(r'^\s*[-_=./\\]+\s*', '', cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'\s*[-_=./\\]+\s*$', '', cleaned, flags=re.MULTILINE)
    
    # Final cleanup: remove multiple spaces again
    cleaned = re.sub(r'\s+', ' ', cleaned)
    
    return cleaned.strip()


def normalize_keys(data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalize keys from English to Vietnamese and remove currency field
    
    Args:
        data: List of book dictionaries
        
    Returns:
        List with normalized keys
    """
    logger.info("Normalizing keys...")
    
    normalized_data = []
    for item in data:
        new_item = {}
        for old_key, new_key in KEY_MAPPING.items():
            if old_key in item:
                new_item[new_key] = item[old_key]
        
        # Remove currency field if exists
        if 'currency' in item:
            logger.debug(f"Removed currency field from item")
        
        # Keep other fields that might exist
        for key, value in item.items():
            if key not in KEY_MAPPING and key != 'currency':
                new_item[key] = value
        
        normalized_data.append(new_item)
    
    logger.info(f"Normalized keys for {len(normalized_data)} items")
    return normalized_data


def clean_text_fields(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean special characters from title and description
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with cleaned text fields
    """
    logger.info("Cleaning special characters from text fields...")
    
    if 'tiêu đề' in df.columns:
        df['tiêu đề'] = df['tiêu đề'].astype(str).apply(remove_special_characters)
    
    if 'mô tả' in df.columns:
        df['mô tả'] = df['mô tả'].astype(str).apply(remove_special_characters)
    
    return df


def clean_images_in_book(images: List[str]) -> List[str]:
    """
    Remove duplicate images within a single book
    
    Args:
        images: List of image URLs
        
    Returns:
        List of unique image URLs
    """
    if not images or not isinstance(images, list):
        return []
    
    # Remove duplicates while preserving order
    seen = set()
    unique_images = []
    for img in images:
        if img and img not in seen:
            seen.add(img)
            unique_images.append(img)
    
    return unique_images


def filter_unrelated_images(images: List[str]) -> List[str]:
    """
    Filter out potentially unrelated images based on URL patterns
    Images from the same book usually share similar URL patterns (ISBN, product ID, filename base)
    
    Args:
        images: List of image URLs
        
    Returns:
        Filtered list of image URLs (keeping only main book images)
    """
    if not images or not isinstance(images, list) or len(images) <= 1:
        return images if images else []
    
    def extract_pattern(url: str) -> str:
        """Extract a pattern from URL to identify related images"""
        if not url:
            return ""
        
        # Extract filename without extension
        filename_match = re.search(r'/([^/]+)\.(jpg|jpeg|png|gif)', url, re.IGNORECASE)
        if filename_match:
            filename = filename_match.group(1)
            # Remove common suffixes like _1, _2, -mau2, etc.
            base_name = re.sub(r'[-_]?\d+$', '', filename)  # Remove trailing numbers
            base_name = re.sub(r'[-_]mau\d+$', '', base_name, flags=re.IGNORECASE)  # Remove -mau2, _mau1
            base_name = re.sub(r'[-_]combo.*$', '', base_name, flags=re.IGNORECASE)  # Remove combo suffix
            return base_name.lower()
        
        # Try to extract ISBN or product ID from path
        isbn_match = re.search(r'/(\d{13})/', url)
        if isbn_match:
            return isbn_match.group(1)
        
        return ""
    
    # Group images by pattern
    pattern_groups = {}
    for img in images:
        pattern = extract_pattern(img)
        if pattern:
            if pattern not in pattern_groups:
                pattern_groups[pattern] = []
            pattern_groups[pattern].append(img)
        else:
            # Images without clear pattern go to a separate group
            if 'unknown' not in pattern_groups:
                pattern_groups['unknown'] = []
            pattern_groups['unknown'].append(img)
    
    # If only one pattern group, return all (likely all are main images)
    if len(pattern_groups) == 1:
        return images
    
    # Find the largest group (likely the main book images)
    sorted_groups = sorted(pattern_groups.items(), key=lambda x: len(x[1]), reverse=True)
    largest_group = sorted_groups[0]
    largest_pattern, largest_images = largest_group
    
    # If largest group is significantly larger than others, it's likely the main images
    if len(sorted_groups) > 1:
        second_largest_size = len(sorted_groups[1][1])
        # If largest group is at least 2x larger than second, use it
        if len(largest_images) >= second_largest_size * 2:
            return largest_images
    
    # If groups are similar in size, check if first few images form a pattern
    # Usually first 2-3 images are the main book images
    first_images = images[:min(3, len(images))]
    first_patterns = [extract_pattern(img) for img in first_images]
    
    # If first images share a pattern, keep images with that pattern
    if len(set(first_patterns)) == 1 and first_patterns[0]:
        main_pattern = first_patterns[0]
        if main_pattern in pattern_groups:
            return pattern_groups[main_pattern]
    
    # Fallback: keep first few images (usually the main ones)
    # But also include any images that match the pattern of first image
    if first_patterns[0]:
        main_pattern = first_patterns[0]
        if main_pattern in pattern_groups:
            return pattern_groups[main_pattern]
    
    # Last resort: keep first 5 images (usually main book images)
    return images[:5]


def remove_common_images(df: pd.DataFrame, threshold: int = 5) -> pd.DataFrame:
    """
    Remove images that appear in more than threshold books
    
    Args:
        df: Input DataFrame
        threshold: Maximum number of books an image can appear in
        
    Returns:
        DataFrame with common images removed
    """
    logger.info(f"Removing images that appear in more than {threshold} books...")
    
    if 'ảnh' not in df.columns:
        return df
    
    # Count image occurrences across all books
    image_counter = Counter()
    for images in df['ảnh']:
        if isinstance(images, list):
            for img in images:
                if img:
                    image_counter[img] += 1
    
    # Find images that appear too frequently
    common_images = {img for img, count in image_counter.items() if count > threshold}
    
    logger.info(f"Found {len(common_images)} images appearing in more than {threshold} books")
    
    # Count total images before removal
    total_images_before = sum(len(images) if isinstance(images, list) else 0 for images in df['ảnh'])
    
    # Remove common images from each book
    def filter_common_images(images):
        if not isinstance(images, list):
            return []
        return [img for img in images if img not in common_images]
    
    df['ảnh'] = df['ảnh'].apply(filter_common_images)
    
    # Count total images after removal
    total_images_after = sum(len(images) if isinstance(images, list) else 0 for images in df['ảnh'])
    
    removed_count = total_images_before - total_images_after
    logger.info(f"Removed {removed_count} common images from books")
    return df


def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize data types and values
    
    Args:
        df: Input DataFrame
        
    Returns:
        Normalized DataFrame
    """
    logger.info("Normalizing data types...")
    
    # Convert năm xuất bản to int
    if 'năm xuất bản' in df.columns:
        df['năm xuất bản'] = pd.to_numeric(df['năm xuất bản'], errors='coerce').astype('Int64')
    
    # Convert số trang to int
    if 'số trang' in df.columns:
        df['số trang'] = pd.to_numeric(df['số trang'], errors='coerce').astype('Int64')
    
    # Price is already int from JSON, but ensure it's correct
    if 'giá' in df.columns:
        df['giá'] = pd.to_numeric(df['giá'], errors='coerce').astype('Int64')
    
    # Normalize thể loại: strip and lowercase
    if 'thể loại' in df.columns:
        df['thể loại'] = df['thể loại'].astype(str).str.strip().str.lower()
        df['thể loại'] = df['thể loại'].replace('nan', None)
    
    # Strip other string fields
    string_fields = ['tiêu đề', 'tác giả', 'nhà xuất bản', 'mô tả', 'ảnh bìa']
    for field in string_fields:
        if field in df.columns:
            df[field] = df[field].astype(str).str.strip()
            df[field] = df[field].replace('nan', None)
    
    # Clean images: remove duplicates within each book
    if 'ảnh' in df.columns:
        df['ảnh'] = df['ảnh'].apply(clean_images_in_book)
        # Filter out potentially unrelated images based on URL patterns
        df['ảnh'] = df['ảnh'].apply(filter_unrelated_images)
    
    # Set ảnh bìa from first image in ảnh list
    if 'ảnh' in df.columns:
        def get_first_image(images):
            if isinstance(images, list) and len(images) > 0:
                return images[0]
            return None
        
        # Always set ảnh bìa from first image in ảnh list
        if 'ảnh bìa' not in df.columns:
            df['ảnh bìa'] = None
        
        # Set ảnh bìa from first image
        df['ảnh bìa'] = df['ảnh'].apply(get_first_image)
    
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove items without title or description
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    initial_count = len(df)
    
    # Remove items without tiêu đề or mô tả
    df = df.dropna(subset=['tiêu đề', 'mô tả'])
    
    # Remove items with empty tiêu đề or mô tả
    df = df[df['tiêu đề'].astype(str).str.strip() != '']
    df = df[df['mô tả'].astype(str).str.strip() != '']
    
    removed_count = initial_count - len(df)
    logger.info(f"Removed {removed_count} items with missing tiêu đề or mô tả")
    logger.info(f"Remaining items: {len(df)}")
    
    return df


def handle_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicates based on (tiêu đề, tác giả)
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with duplicates removed
    """
    initial_count = len(df)
    
    # Remove duplicates by (tiêu đề, tác giả)
    df_cleaned = df.drop_duplicates(subset=['tiêu đề', 'tác giả'], keep='first')
    
    removed_count = initial_count - len(df_cleaned)
    logger.info(f"Removed {removed_count} duplicate items")
    logger.info(f"Remaining items: {len(df_cleaned)}")
    
    return df_cleaned


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle outliers in price and pages using percentile clipping and IQR
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with outliers handled
    """
    logger.info("Handling outliers...")
    
    # Price outlier handling using percentile clipping (1% - 99%)
    if 'giá' in df.columns:
        price_valid = df['giá'].notna()
        if price_valid.sum() > 0:
            price_values = df.loc[price_valid, 'giá']
            lower_bound = price_values.quantile(0.01)
            upper_bound = price_values.quantile(0.99)
            
            clipped_count = 0
            for idx in df.index:
                if df.loc[idx, 'giá'] is not None:
                    if df.loc[idx, 'giá'] < lower_bound:
                        df.loc[idx, 'giá'] = int(lower_bound)
                        clipped_count += 1
                    elif df.loc[idx, 'giá'] > upper_bound:
                        df.loc[idx, 'giá'] = int(upper_bound)
                        clipped_count += 1
            
            logger.info(f"Clipped {clipped_count} price values using percentile (1%-99%)")
    
    # Pages outlier handling using IQR
    if 'số trang' in df.columns:
        pages_valid = df['số trang'].notna()
        if pages_valid.sum() > 0:
            pages_values = df.loc[pages_valid, 'số trang']
            Q1 = pages_values.quantile(0.25)
            Q3 = pages_values.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Set outliers to None
            outlier_count = 0
            for idx in df.index:
                pages_val = df.loc[idx, 'số trang']
                # Check if value is not None/NA and is valid
                if pd.notna(pages_val) and isinstance(pages_val, (int, float)):
                    if pages_val <= 0 or pages_val < lower_bound or pages_val > upper_bound:
                        df.loc[idx, 'số trang'] = None
                        outlier_count += 1
            
            logger.info(f"Set {outlier_count} page values to None (outliers or <= 0)")
    
    return df


def save_output(df: pd.DataFrame, output_path: Path):
    """
    Save cleaned data to parquet file
    
    Args:
        df: Cleaned DataFrame
        output_path: Path to save parquet file
    """
    logger.info(f"Saving cleaned data to {output_path}")
    
    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Select only required columns (using Vietnamese keys)
    required_columns = [
        'id', 'tiêu đề', 'tác giả', 'nhà xuất bản', 'năm xuất bản',
        'số trang', 'thể loại', 'giá', 'mô tả', 'ảnh bìa', 'ảnh'
    ]
    
    # Check which columns exist and add missing ones as None
    available_columns = [col for col in required_columns if col in df.columns]
    
    # Add missing columns with None values
    for col in required_columns:
        if col not in df.columns and col != 'id':
            df[col] = None
            available_columns.append(col)
    
    df_output = df[required_columns].copy()
    
    # Ensure images column is properly formatted (list)
    if 'ảnh' in df_output.columns:
        df_output['ảnh'] = df_output['ảnh'].apply(
            lambda x: x if isinstance(x, list) else ([] if pd.isna(x) else [])
        )
    
    # Save to parquet
    df_output.to_parquet(output_path, index=False, engine='pyarrow')
    
    logger.info(f"Saved {len(df_output)} items to {output_path}")


def main():
    """
    Main function to run data cleaning pipeline
    """
    try:
        # Load all JSON files
        raw_data = load_all_json_files(RAW_DATA_DIR)
        initial_count = len(raw_data)
        logger.info(f"Initial item count: {initial_count}")
        
        # Normalize keys
        normalized_data = normalize_keys(raw_data)
        
        # Convert to DataFrame
        df = pd.DataFrame(normalized_data)
        
        # Add auto-increment id
        df['id'] = range(1, len(df) + 1)
        
        # Clean text fields (remove special characters)
        df = clean_text_fields(df)
        
        # Normalize data
        df = normalize_data(df)
        
        # Remove common images (appearing in > 5 books)
        df = remove_common_images(df, threshold=5)
        
        # Handle missing values
        df = handle_missing_values(df)
        after_missing_count = len(df)
        
        # Handle duplicates
        df = handle_duplicates(df)
        after_duplicate_count = len(df)
        
        # Handle outliers
        df = handle_outliers(df)
        
        # Reorder columns: id first, then others
        column_order = ['id'] + [col for col in df.columns if col != 'id']
        df = df[column_order]
        
        # Save output
        save_output(df, PROCESSED_DATA_PATH)
        
        # Summary
        logger.info("=" * 50)
        logger.info("Data Cleaning Summary:")
        logger.info(f"  Initial items: {initial_count}")
        logger.info(f"  After removing missing: {after_missing_count}")
        logger.info(f"  After removing duplicates: {after_duplicate_count}")
        logger.info(f"  Final items: {len(df)}")
        logger.info("=" * 50)
        
    except FileNotFoundError as e:
        logger.error(f"Error: {e}")
        logger.error("Please ensure the raw data directory exists at data/raw/")
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)


if __name__ == "__main__":
    main()
