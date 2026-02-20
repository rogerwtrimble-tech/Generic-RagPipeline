# patent_ingestion_v2.py
import os
# Load environment variables FIRST so that settings like HF_HUB_OFFLINE take effect
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass 

import logging
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter as CharacterTextSplitter
import uuid


import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
from embeddings import embeddings  # Shared embeddings module
import pandas as pd

# --------------------------
# Configuration
# --------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(PROJECT_DIR, "chroma_patents")
PARQUET_DIR = os.path.join(PROJECT_DIR, "patents_store")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("patent_ingestion")

# --------------------------
# Helpers
# --------------------------

PATENT_SECTIONS = [
    "ABSTRACT",
    "BACKGROUND OF THE INVENTION",
    "BACKGROUND", 
    "BRIEF SUMMARY OF THE INVENTION",
    "SUMMARY OF THE INVENTION",
    "SUMMARY",
    "BRIEF DESCRIPTION OF THE DRAWINGS",
    "DETAILED DESCRIPTION OF THE PREFERRED EMBODIMENTS",
    "DETAILED DESCRIPTION OF THE INVENTION",
    "DETAILED DESCRIPTION",
    "DETALED DESCRIPTION",  # Typos in some patents (e.g. US5493692)
    "DESCRIPTION OF THE PREFERRED EMBODIMENTS",
    "DESCRIPTION OF THE PREFERRED EMBODIMENT",
    "CLAIMS",
    "WHAT IS CLAIMED"
]

def extract_text_pypdf(pdf_path: str) -> str:
    """Extract full text from a PDF using pypdf (Default)."""
    text = []
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
    except Exception as e:
        logger.error(f"[ERROR] Failed to read {pdf_path}: {e}")
    return "\n".join(text)

def extract_text_tesseract(pdf_path: str) -> str:
    """Extract full text from a PDF using Tesseract OCR."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError:
        logger.error("[ERROR] Tesseract dependencies missing. Please run: pip install pdf2image pytesseract")
        logger.error("Falling back to pypdf.")
        return extract_text_pypdf(pdf_path)

    text = []
    try:
        logger.info(f"Converting {pdf_path} to images for OCR...")
        images = convert_from_path(pdf_path)
        
        for i, image in enumerate(images):
            # logger.info(f"OCRing page {i+1}...")
            page_text = pytesseract.image_to_string(image)
            text.append(page_text)
            
    except Exception as e:
        logger.error(f"[ERROR] OCR failed for {pdf_path}: {e}")
        return ""
        
    return "\n".join(text)

def extract_text_from_pdf(pdf_path: str) -> str:
    """Dispatcher for PDF extraction."""
    parser = os.getenv("PDF_PARSER", "pypdf").lower()
    
    raw_text = ""
    if parser == "tesseract":
        logger.info(f"[INFO] Using Tesseract OCR for {pdf_path}")
        raw_text = extract_text_tesseract(pdf_path)
        # If OCR fails/returns empty, fallback handled inside specific func or check here
        if not raw_text.strip():
             logger.warning("[WARN] OCR returned empty text, trying pypdf fallback.")
             raw_text = extract_text_pypdf(pdf_path)
    else:
        logger.info(f"[INFO] Using pypdf for {pdf_path}")
        raw_text = extract_text_pypdf(pdf_path)
    
    # Pre-process: Force known headers to be on their own lines
    full_text = raw_text
    for header in PATENT_SECTIONS:
        # We only want to split if the header is uppercase in the text
        full_text = full_text.replace(f" {header} ", f"\n\n{header}\n")
        full_text = full_text.replace(f".{header} ", f".\n\n{header}\n")
        
        if header == "ABSTRACT":
             full_text = full_text.replace("(57) ABSTRACT", "\n(57) ABSTRACT\n")
             full_text = full_text.replace("(57)ABSTRACT", "\n(57) ABSTRACT\n")
             
    return full_text

def find_longest_match(line, candidates):
    """Find the longest matching section header at the start of the line."""
    line_upper = line.upper().strip()
    
    # Common OCR noise removal (e.g. "57 ABSTRACT" -> "ABSTRACT")
    # We remove leading digits/punctuation if they are followed by a candidate
    cleaned_line = line_upper
    
    # Explicitly remove common patent INID codes like [57]
    cleaned_line = cleaned_line.replace("[57]", "").replace("(57)", "").strip()
    
    if len(cleaned_line) > 0 and cleaned_line[0].isdigit():
        # Remove leading "57" or "1." etc
        import re
        cleaned_line = re.sub(r'^[\d\W]+', '', cleaned_line).strip()
        
    # Space-collapsed version (e.g. "A B S T R A C T" -> "ABSTRACT")
    # We apply this to BOTH the original line (in case it started with space) 
    # and the cleaned line (in case it had digits)
    collapsed_line = line_upper.replace(" ", "")
    collapsed_cleaned_line = cleaned_line.replace(" ", "")

    for s in sorted(candidates, key=len, reverse=True):
        # Check exact match on cleaned line
        if line_upper == s or cleaned_line == s:
             return s
             
        # Check collapsed match (ONLY if s is long enough to avoid "A I" matching "AI")
        if len(s) > 3:
             if collapsed_line == s or collapsed_cleaned_line == s:
                 return s
             
        # Check start with space/punctuation
        if line_upper.startswith(s + " ") or line_upper.startswith(s + ".") or line_upper.startswith(s + ":"):
             return s
             
        # Check if it was "57 ABSTRACT" -> Cleaned "ABSTRACT"
        if cleaned_line.startswith(s + " ") or cleaned_line.startswith(s + ":"):
            return s
            
        # Fallback: Allow if header is the dominant part of the line (heuristic)
        if s in line_upper:
            # If the header is > 70% of the line, take it.
            if len(s) / len(line_upper) > 0.7:
                return s
                
            prefix = line_upper.split(s)[0].strip()
            # If prefix looks like a bullet/number "1. " or "(a) "
            if len(prefix) < 6 and (prefix.replace('.','').replace('(','').replace(')','').isnumeric() or not prefix):
                return s
    return None

def segment_text_by_section(full_text):
    """Split text into logical sections based on headers."""
    lines = full_text.split('\n')
    sections = []
    current_section_name = "HEADER/METADATA"
    current_lines = []

    for line in lines:
        detected = find_longest_match(line, PATENT_SECTIONS)
        if detected:
            if current_lines:
                sections.append({
                    "name": current_section_name,
                    "content": "\n".join(current_lines)
                })
            current_section_name = detected
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append({
            "name": current_section_name,
            "content": "\n".join(current_lines)
        })
    return sections

def chunk_text(text: str, pdf_file: str, max_chunk_size: int = 1000):
    """Split text into chunks, respecting section boundaries."""
    sections = segment_text_by_section(text)
    
    splitter = CharacterTextSplitter(
        chunk_size=max_chunk_size,
        chunk_overlap=100
    )

    chunk_data = []
    chunk_counter = 0

    for sec in sections:
        if not sec['content'].strip():
            continue
            
        chunks = splitter.split_text(sec['content'])
        for chunk in chunks:
            chunk_id = f"{Path(pdf_file).name}_chunk{chunk_counter}_{uuid.uuid4().hex[:8]}"
            chunk_data.append({
                "id": chunk_id,
                "text": chunk,
                "metadata": {
                    "section": sec['name'], 
                    "source": Path(pdf_file).name
                }
            })
            chunk_counter += 1

    return chunk_data

# --------------------------
# Main ingestion
# --------------------------
def ingest_patents(folder_path: str):
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        logger.error(f"Folder not found: {folder_path}")
        return

    # Initialize Chroma Client
    os.makedirs(CHROMA_DB_DIR, exist_ok=True)
    os.makedirs(PARQUET_DIR, exist_ok=True)
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_DB_DIR,
        settings=Settings(anonymized_telemetry=False),
        tenant=DEFAULT_TENANT,
        database=DEFAULT_DATABASE,
    )
    
    collection = chroma_client.get_or_create_collection(name="patents")

    logger.info(f"[INFO] Using shared embedding model...")

    for pdf_file in folder.glob("*.pdf"):
        logger.info(f"[INFO] Extracting {pdf_file.name}")
        text = extract_text_from_pdf(pdf_file)
        if not text.strip():
            logger.warning(f"[WARN] No text found in {pdf_file.name}, skipping.")
            continue

        chunks = chunk_text(text, pdf_file)
        if not chunks:
            logger.warning(f"[WARN] No chunks generated for {pdf_file.name}")
            continue

        # Prepare lists for Chroma
        doc_ids = [c["id"] for c in chunks]
        doc_metadatas = [c["metadata"] for c in chunks]
        doc_texts = [c["text"] for c in chunks] # We need text for embedding
        
        
        # 1. Save full content to Parquet
        # Flatten metadata to avoid complex type issues in Parquet if pyarrow specific types aren't inferred correctly
        flat_chunks = []
        for c in chunks:
            item = {
                "id": c["id"],
                "text": c["text"],
                # Add specific metadata fields as top-level columns
                "section": c["metadata"].get("section", ""),
                "source": c["metadata"].get("source", ""),
                # Keep original metadata dict for Chroma if needed, but for Parquet flat is safer
            }
            flat_chunks.append(item)
            
        df = pd.DataFrame(flat_chunks)
        parquet_path = os.path.join(PARQUET_DIR, f"{pdf_file.name}.parquet")
        df.to_parquet(parquet_path, index=False)
        logger.info(f"[OK] Saved {len(chunks)} chunks to {parquet_path}")

        # Compute embeddings using the shared model
        doc_embeddings = embeddings.embed_documents(doc_texts)

        # 2. Add to Chroma (Store EMPTY documents to save space, we only need IDs/Metadata/Embeddings)
        # Note: We pass empty strings for 'documents' because we will retrieve text from Parquet.
        empty_docs = ["" for _ in chunks]

        try:
            collection.add(
                documents=empty_docs, 
                metadatas=doc_metadatas, 
                ids=doc_ids,
                embeddings=doc_embeddings
            )
            logger.info(f"[OK] Ingested {len(chunks)} chunks from {pdf_file.name}")
        except Exception as e:
            logger.error(f"[ERROR] Failed to add chunks from {pdf_file.name}: {e}")
            
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-folder", type=str, default="./patents", help="Folder with patent PDFs")
    args = parser.parse_args()
    
    ingest_patents(args.ingest_folder)
