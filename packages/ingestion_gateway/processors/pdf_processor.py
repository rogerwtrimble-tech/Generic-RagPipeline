try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

import logging
from typing import List, Dict, Optional
import re

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Legacy Logic Port: Section Awareness
# -------------------------------------------------------------------------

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

def find_longest_match(line: str, candidates: List[str]) -> Optional[str]:
    """Find the longest matching section header at the start of the line."""
    line_upper = line.upper().strip()
    
    # Common OCR noise removal (e.g. "57 ABSTRACT" -> "ABSTRACT")
    # We remove leading digits/punctuation if they are followed by a candidate
    cleaned_line = line_upper
    
    # Explicitly remove common patent INID codes like [57]
    cleaned_line = cleaned_line.replace("[57]", "").replace("(57)", "").strip()
    
    if len(cleaned_line) > 0 and cleaned_line[0].isdigit():
        # Remove leading "57" or "1." etc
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

def segment_text_by_section(full_text: str) -> List[Dict[str, str]]:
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

# -------------------------------------------------------------------------
# Classes
# -------------------------------------------------------------------------

# -------------------------------------------------------------------------
# OCR & Extraction Helpers
# -------------------------------------------------------------------------
try:
    from pdf2image import convert_from_path
    import pytesseract
except ImportError:
    convert_from_path = None
    pytesseract = None

def extract_text_tesseract(file_path: str) -> str:
    """Extract full text from a PDF using Tesseract OCR."""
    if not convert_from_path or not pytesseract:
        logger.warning("Tesseract dependencies missing. Please run: pip install pdf2image pytesseract")
        return ""

    text = []
    try:
        logger.info("Using Tesseract OCR for %s", file_path)
        images = convert_from_path(file_path)
        for i, image in enumerate(images):
            # print(f"OCRing page {i+1}...")
            page_text = pytesseract.image_to_string(image)
            text.append(page_text)
    except Exception as e:
        logger.error("OCR failed for %s: %s", file_path, e)
        return ""
        
    return "\n".join(text)

class PDFLoader:
    def clean_text(self, text: str) -> str:
        """
        Robustly clean extracted text to remove:
        1. Standalone margin line numbers (5, 10, 15...).
        2. Patent header/footer artifacts.
        """
        lines = text.split('\n')
        cleaned_lines = []
        
        # Regex for lines that are JUST a number (standalone line numbers from margin)
        # Matches " 5 ", "10", "[5]", etc.
        margin_num_pattern = re.compile(r'^\s*[\(\[]?\d+[\)\]]?\s*$')
        
        # Regex for patent page artifacts like "U.S. Patent Feb. 20, 1996 Sheet 10 of 17 5,493,692"
        artifact_pattern = re.compile(r'U\.S\.\s*Patent.*Sheet.*of|^\s*\d+,\d+,\d+\s*$')

        for line in lines:
            line_strip = line.strip()
            
            # Skip empty lines
            if not line_strip:
                cleaned_lines.append("")
                continue
                
            # Skip margin numbers
            if margin_num_pattern.match(line_strip):
                continue
                
            # Skip single-character artifacts (like "O") or very short noise lines
            # But allow if it's a list marker like "(a)" or "1." (already handled by margin_num but good to be safe)
            if len(line_strip) == 1 and not line_strip.isalnum():
                continue
            if line_strip == "O" or line_strip == "o": # Specific noise found in US5493692
                continue
                
            # Skip page headers/artifacts
            if artifact_pattern.search(line_strip):
                continue
                
            cleaned_lines.append(line)
            
        return "\n".join(cleaned_lines)

    def load(self, file_path: str) -> str:
        # 1. Try pypdf first
        # ------------------
        if not PdfReader:
            raise ImportError("pypdf not installed")
            
        reader = PdfReader(file_path)
        text = []
        try:
            for page in reader.pages:
                text.append(page.extract_text() or "")
        except Exception as e:
            logger.warning("pypdf failed for %s: %s", file_path, e)
        
        full_text = "\n".join(text)
        
        # 2. Fallback to OCR if pypdf returns empty
        # -----------------------------------------
        if not full_text.strip():
            logger.warning("No text found in %s via pypdf. Attempting OCR fallback.", file_path)
            ocr_text = extract_text_tesseract(file_path)
            if ocr_text.strip():
                full_text = ocr_text
            else:
                logger.warning("OCR also returned empty text for %s.", file_path)

        # 3. Robust Cleaning (Sophisticated Regex Scheme)
        # -----------------------------------------------
        full_text = self.clean_text(full_text)

        # 4. Pre-process: Force known headers to be on their own lines (Legacy logic)
        # ---------------------------------------------------------------------------
        for header in PATENT_SECTIONS:
            # We only want to split if the header is uppercase in the text
            # This logic comes from legacy/patent_ingestion_v2.py
            full_text = full_text.replace(f" {header} ", f"\n\n{header}\n")
            full_text = full_text.replace(f".{header} ", f".\n\n{header}\n")
            
            if header == "ABSTRACT":
                 full_text = full_text.replace("(57) ABSTRACT", "\n(57) ABSTRACT\n")
                 full_text = full_text.replace("(57)ABSTRACT", "\n(57) ABSTRACT\n")
                 
        return full_text

class RecursiveCharacterProcessor:
    def __init__(self, chunk_size=1000, chunk_overlap=100):
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        except ImportError:
             raise ImportError("langchain-text-splitters not installed")

    def process(self, text: str, metadata: Dict) -> List[Dict]:
        # NEW LOGIC: Segment by section first
        sections = segment_text_by_section(text)
        
        all_chunks = []
        base_source = metadata.get("source", "doc")
        
        chunk_counter = 0
        
        for sec in sections:
            content = sec['content'].strip()
            if not content:
                continue
                
            # STRATEGY: If section is small enough (e.g. < 2000 chars), keep it as ONE chunk.
            # This prevents "SUMMARY" from being split into 3 small chunks.
            # Otherwise, split it.
            if len(content) < 2000:
                all_chunks.append({
                    "text": content,
                    "metadata": {**metadata, "section": sec["name"]},
                    "id": f"{base_source}_{sec['name'].replace(' ', '_')}_{chunk_counter}"
                })
                chunk_counter += 1
            else:
                # Split the section content into smaller chunks
                section_chunks = self.splitter.split_text(content)
                
                for chunk_text in section_chunks:
                    # Create a chunk with extended metadata
                    chunk_meta = metadata.copy()
                    chunk_meta["section"] = sec["name"]
                    
                    # ENHANCEMENT: Explicitly tag the text with the section name.
                    # This ensures that vector retrieval matches "DETAILED DESCRIPTION" 
                    # even for chunks deep inside the section that don't satisfy the header.
                    tagged_text = f"SECTION: {sec['name']}\n{chunk_text}"
                    
                    all_chunks.append({
                        "text": tagged_text,
                        "metadata": chunk_meta,
                        "id": f"{base_source}_{sec['name'].replace(' ', '_')}_{chunk_counter}"
                    })
                    chunk_counter += 1
                
        return all_chunks
