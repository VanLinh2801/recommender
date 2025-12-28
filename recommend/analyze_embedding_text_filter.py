"""
Phan tich file embedding_text de xem co bao nhieu mau bi filter
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import sys
import io

# Set UTF-8 encoding for output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Paths
INPUT_FILE = Path(__file__).parent.parent / "data" / "processed" / "books_embedding_text.jsonl"

# Filter thresholds tu train script
MIN_TEXT_LENGTH = 10  # Tu train_vietnamese_embedding_bge_m3.py
MAX_TEXT_LENGTH = 2700  # Tu train_vietnamese_embedding_bge_m3.py (da tang tu 2000 len 2700)

# Thresholds tu generate_embedding_text.py
MIN_WORDS_GEN = 30
MIN_CHARS_GEN = 200
MAX_WORDS_GEN = 500
MAX_CHARS_GEN = 3000

def clean_text(text: str) -> str:
    """Clean text nhu trong train script"""
    if not text or not isinstance(text, str):
        return ""
    import re
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    return text

def analyze_file():
    """Phan tich file embedding_text"""
    output_lines = []
    output_lines.append("=" * 80)
    output_lines.append("PHAN TICH FILE EMBEDDING_TEXT")
    output_lines.append("=" * 80)
    
    stats = {
        'total_lines': 0,
        'valid_json': 0,
        'empty_after_clean': 0,
        'too_short_train': 0,  # < MIN_TEXT_LENGTH (10)
        'too_long_train': 0,    # > MAX_TEXT_LENGTH (2000)
        'too_short_gen': 0,     # < MIN_CHARS_GEN (200)
        'too_long_gen': 0,      # > MAX_CHARS_GEN (3000)
        'valid_for_train': 0,
        'text_lengths': [],
        'word_counts': []
    }
    
    output_lines.append(f"\nDoc file: {INPUT_FILE}")
    
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            stats['total_lines'] += 1
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                stats['valid_json'] += 1
                
                book_id = data.get("book_id")
                embedding_text = data.get("embedding_text", "")
                
                # Clean nhu trong train script
                cleaned_text = clean_text(embedding_text)
                
                if not cleaned_text:
                    stats['empty_after_clean'] += 1
                    continue
                
                text_len = len(cleaned_text)
                word_count = len(cleaned_text.split())
                
                stats['text_lengths'].append(text_len)
                stats['word_counts'].append(word_count)
                
                # Check train script filters
                if text_len < MIN_TEXT_LENGTH:
                    stats['too_short_train'] += 1
                    continue
                
                if text_len > MAX_TEXT_LENGTH:
                    stats['too_long_train'] += 1
                    continue
                
                # Check generate script filters (de so sanh)
                if text_len < MIN_CHARS_GEN:
                    stats['too_short_gen'] += 1
                
                if text_len > MAX_CHARS_GEN:
                    stats['too_long_gen'] += 1
                
                stats['valid_for_train'] += 1
                
            except json.JSONDecodeError as e:
                output_lines.append(f"Invalid JSON at line {line_num}: {e}")
                continue
    
    # Print results
    output_lines.append("\n" + "=" * 80)
    output_lines.append("KET QUA PHAN TICH")
    output_lines.append("=" * 80)
    output_lines.append(f"\nTong so dong trong file: {stats['total_lines']}")
    output_lines.append(f"So dong JSON hop le: {stats['valid_json']}")
    output_lines.append(f"So mau hop le cho training: {stats['valid_for_train']}")
    if stats['valid_json'] > 0:
        output_lines.append(f"Ty le giu lai: {stats['valid_for_train']/stats['valid_json']*100:.1f}%")
    
    output_lines.append("\n" + "-" * 80)
    output_lines.append("CAC MAU BI LOAI BO:")
    output_lines.append("-" * 80)
    output_lines.append(f"  - Empty sau khi clean: {stats['empty_after_clean']}")
    output_lines.append(f"  - Qua ngan (< {MIN_TEXT_LENGTH} chars): {stats['too_short_train']}")
    output_lines.append(f"  - Qua dai (> {MAX_TEXT_LENGTH} chars): {stats['too_long_train']}")
    output_lines.append(f"  - Tong bi loai: {stats['empty_after_clean'] + stats['too_short_train'] + stats['too_long_train']}")
    
    output_lines.append("\n" + "-" * 80)
    output_lines.append("SO SANH VOI THRESHOLDS CUA GENERATE_EMBEDDING_TEXT.PY:")
    output_lines.append("-" * 80)
    output_lines.append(f"  - Qua ngan theo generate (< {MIN_CHARS_GEN} chars): {stats['too_short_gen']}")
    output_lines.append(f"  - Qua dai theo generate (> {MAX_CHARS_GEN} chars): {stats['too_long_gen']}")
    
    if stats['text_lengths']:
        output_lines.append("\n" + "-" * 80)
        output_lines.append("THONG KE DO DAI TEXT:")
        output_lines.append("-" * 80)
        output_lines.append(f"  - Mean: {np.mean(stats['text_lengths']):.1f} chars")
        output_lines.append(f"  - Median: {np.median(stats['text_lengths']):.1f} chars")
        output_lines.append(f"  - Min: {np.min(stats['text_lengths'])} chars")
        output_lines.append(f"  - Max: {np.max(stats['text_lengths'])} chars")
        output_lines.append(f"  - Q25: {np.percentile(stats['text_lengths'], 25):.1f} chars")
        output_lines.append(f"  - Q75: {np.percentile(stats['text_lengths'], 75):.1f} chars")
        output_lines.append(f"  - Q95: {np.percentile(stats['text_lengths'], 95):.1f} chars")
        output_lines.append(f"  - Q99: {np.percentile(stats['text_lengths'], 99):.1f} chars")
        
        # Count samples > MAX_TEXT_LENGTH
        over_2000 = sum(1 for x in stats['text_lengths'] if x > MAX_TEXT_LENGTH)
        output_lines.append(f"\n  - So mau > {MAX_TEXT_LENGTH} chars: {over_2000} ({over_2000/len(stats['text_lengths'])*100:.1f}%)")
    
    if stats['word_counts']:
        output_lines.append("\n" + "-" * 80)
        output_lines.append("THONG KE SO TU:")
        output_lines.append("-" * 80)
        output_lines.append(f"  - Mean: {np.mean(stats['word_counts']):.1f} tu")
        output_lines.append(f"  - Median: {np.median(stats['word_counts']):.1f} tu")
        output_lines.append(f"  - Min: {np.min(stats['word_counts'])} tu")
        output_lines.append(f"  - Max: {np.max(stats['word_counts'])} tu")
    
    output_lines.append("\n" + "=" * 80)
    output_lines.append("KET LUAN:")
    output_lines.append("=" * 80)
    output_lines.append(f"  - File co {stats['valid_json']} mau")
    output_lines.append(f"  - Script train se giu lai {stats['valid_for_train']} mau")
    if stats['valid_json'] > 0:
        output_lines.append(f"  - Mat {stats['valid_json'] - stats['valid_for_train']} mau ({100 - stats['valid_for_train']/stats['valid_json']*100:.1f}%)")
    
    if stats['too_long_train'] > 0 and stats['text_lengths']:
        suggested_max = int(np.percentile(stats['text_lengths'], 95))
        output_lines.append(f"\nVAN DE: Co {stats['too_long_train']} mau bi loai vi qua dai (> {MAX_TEXT_LENGTH} chars)")
        output_lines.append(f"   De xuat: Tang MAX_TEXT_LENGTH trong train script len it nhat {suggested_max}")
    
    # Write to file
    output_file = Path(__file__).parent / "visualize" / "text" / "filter_analysis.txt"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(output_lines))
    
    # Print to console
    for line in output_lines:
        try:
            print(line)
        except:
            print(line.encode('ascii', 'ignore').decode('ascii'))
    
    print(f"\nKet qua da luu vao: {output_file}")

if __name__ == "__main__":
    analyze_file()
