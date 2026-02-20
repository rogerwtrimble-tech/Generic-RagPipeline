import os
from .processors.pdf_processor import PDFLoader, RecursiveCharacterProcessor

def process_file(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 100) -> list[dict]:
    """
    Simple factory-like function to process a file.
    """
    if file_path.endswith(".pdf"):
        loader = PDFLoader()
        text = loader.load(file_path)
        
        processor = RecursiveCharacterProcessor(chunk_size, chunk_overlap)
        return processor.process(text, {"source": os.path.basename(file_path)})
    else:
        # Fallback for text files
        with open(file_path, "r") as f:
            text = f.read()
        processor = RecursiveCharacterProcessor(chunk_size, chunk_overlap)
        return processor.process(text, {"source": os.path.basename(file_path)})
