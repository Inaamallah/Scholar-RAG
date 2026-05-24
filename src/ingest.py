import os
import json
from pathlib import Path
import pymupdf4llm
import hashlib
from langchain_text_splitters import RecursiveCharacterTextSplitter

print("Setting up paths...")
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "data" / "raw_pdfs"
OUTPUT_FILE = BASE_DIR / "data" / "processed_chunks.json"

# Ensure directories exist
PDF_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

def parse_and_chunk_pdfs():
    print("Configuring semantic splitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,       
        chunk_overlap=200,     
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_document_chunks = []

    print("Starting native C++ document ingestion (Zero AI Models)...")
    for pdf_file in os.listdir(PDF_DIR):
        if not pdf_file.endswith(".pdf"):
            continue
            
        pdf_path = PDF_DIR / pdf_file
        print(f"\nProcessing: {pdf_file}...")

        try:
            # THE FIX: Read the PDF byte-code directly into Markdown. 
            # This takes seconds and uses almost no RAM.
            markdown_text = pymupdf4llm.to_markdown(str(pdf_path))

            # Split into semantic chunks
            chunks = text_splitter.split_text(markdown_text)

            # Tag with metadata
            for i, chunk_text in enumerate(chunks):
    
                # 1. Generate a deterministic hash based strictly on the text
                chunk_hash = hashlib.md5(chunk_text.encode("utf-8")).hexdigest()
                
                all_document_chunks.append({
                    "chunk_id": chunk_hash,                     # Production-grade stable ID
                    "source_document": pdf_file,                
                    "chunk_index": i,                           # Preserves the sequential order!
                    "human_readable_ref": f"{pdf_file}_{i}",    # Easy debugging string
                    "text": chunk_text
                })
            
            print(f" -> Successfully extracted {len(chunks)} chunks.")

        except Exception as e:
            print(f" -> Error processing {pdf_file}: {e}")

    print("\nSaving results...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_document_chunks, f, indent=4)

    print(f"Success! Saved {len(all_document_chunks)} total chunks to {OUTPUT_FILE}")
    
if __name__ == "__main__":
    parse_and_chunk_pdfs()