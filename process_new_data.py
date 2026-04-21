"""
Extract data from DOCX files in new_data/ folder and create training CSV
"""

import os
import csv
import json
from pathlib import Path

from app.data_paths import ensure_scraped_data_dir, scraped_data_path

try:
    from docx import Document
except ImportError:
    print("Installing python-docx...")
    os.system("pip install python-docx")
    from docx import Document


def extract_text_from_docx(docx_path):
    """Extract all text from a DOCX file."""
    doc = Document(docx_path)
    text = []
    for para in doc.paragraphs:
        if para.text.strip():
            text.append(para.text.strip())
    return text


def parse_qa_pairs_from_docx(docx_path):
    """
    Parse Q&A pairs from DOCX file.
    Assumes format: Questions and answers are separated by structure
    """
    text_lines = extract_text_from_docx(docx_path)
    qa_pairs = []
    
    current_question = None
    current_answer = []
    
    for line in text_lines:
        # Try to detect if line is a question (typically ends with ?)
        if line.endswith('?'):
            # Save previous Q&A if exists
            if current_question and current_answer:
                qa_pairs.append({
                    'Query': current_question,
                    'Ground Truth': ' '.join(current_answer).strip()
                })
            current_question = line
            current_answer = []
        elif current_question:
            # This is part of the answer
            current_answer.append(line)
    
    # Don't forget the last Q&A pair
    if current_question and current_answer:
        qa_pairs.append({
            'Query': current_question,
            'Ground Truth': ' '.join(current_answer).strip()
        })
    
    return qa_pairs


def process_new_data():
    """Main function to process new data from DOCX files."""
    
    base_path = Path(__file__).parent
    new_data_folder = base_path / "new_data"
    data_folder = base_path / "data"
    
    print("="*70)
    print("🔄 Processing New Data from DOCX Files")
    print("="*70)
    
    # Get all DOCX files
    docx_files = list(new_data_folder.glob("*.docx"))
    
    if not docx_files:
        print(f"❌ No DOCX files found in {new_data_folder}")
        return False
    
    print(f"\n📄 Found {len(docx_files)} DOCX file(s):")
    for f in docx_files:
        print(f"   - {f.name}")
    
    # Extract Q&A pairs from all DOCX files
    all_qa_pairs = []
    for docx_file in docx_files:
        print(f"\n📖 Processing {docx_file.name}...")
        try:
            qa_pairs = parse_qa_pairs_from_docx(str(docx_file))
            print(f"   ✅ Extracted {len(qa_pairs)} Q&A pairs")
            all_qa_pairs.extend(qa_pairs)
        except Exception as e:
            print(f"   ❌ Error processing {docx_file.name}: {str(e)}")
    
    if not all_qa_pairs:
        print("\n❌ No Q&A pairs extracted from DOCX files")
        return False
    
    print(f"\n📊 Total Q&A pairs extracted: {len(all_qa_pairs)}")
    
    # Save to CSV
    output_csv = data_folder / "training_dataset_new.csv"
    
    print(f"\n💾 Saving to {output_csv}...")
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['Query', 'Ground Truth'])
        writer.writeheader()
        writer.writerows(all_qa_pairs)
    
    print(f"   ✅ Saved {len(all_qa_pairs)} Q&A pairs to {output_csv.name}")
    
    # Delete old data files
    print("\n🗑️  Deleting old data files...")
    old_files = [
        "augmented.csv",
        "data.txt",
        "data2.csv",
        "final.csv",
        "labeled-data.csv",
        "pre-final.csv",
        "training_dataset_enhanced.csv",
        "training_dataset_qa.csv",
        "query_benchmark_400.csv"
    ]
    
    deleted_count = 0
    for file_name in old_files:
        file_path = data_folder / file_name
        if file_path.exists():
            try:
                file_path.unlink()
                print(f"   ✅ Deleted {file_name}")
                deleted_count += 1
            except Exception as e:
                print(f"   ⚠️  Could not delete {file_name}: {str(e)}")
    
    print(f"\n   Total deleted: {deleted_count} files")
    
    # Clean the canonical scraped-data folder so everything stays in one place.
    ensure_scraped_data_dir()
    scraped_files = [
        "combined_scraped_data.json",
        "scraped_data.json",
        "placement_data.json",
        "quora_nit_jsr_data.json",
        "campus_distances.json",
        "distance_data.json",
        "distance_scraped_ddg.json",
        "nit_jsr_distance_facts.json",
    ]

    print("\n🗑️  Cleaning scraped data folder...")
    for file_name in scraped_files:
        file_path = scraped_data_path(file_name)
        if file_path.exists():
            try:
                file_path.unlink()
                print(f"   ✅ Deleted {file_name}")
            except Exception as e:
                print(f"   ⚠️  Could not delete {file_name}: {str(e)}")
    
    print("\n" + "="*70)
    print("✅ Data Processing Complete!")
    print("="*70)
    print(f"\n📋 Next Steps:")
    print(f"1. Review the new training dataset: data/training_dataset_new.csv")
    print(f"2. Train the model: python app/finetune_mistral_lora.py")
    print(f"3. Embed the new data: python app/embed_data.py")
    
    return True


if __name__ == "__main__":
    process_new_data()
