import chromadb
import os
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(PROJECT_DIR, "data", "chroma_db")

client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
collection = client.get_collection("rag_collection")

# Get first 10 items to see their metadata
results = collection.get(limit=10, include=["metadatas", "documents"])

print("--- Inspecting Metadata ---")
for i, meta in enumerate(results["metadatas"]):
    doc_snippet = results["documents"][i][:50].replace("\n", " ")
    print(f"Chunk {i}: Section='{meta.get('section', 'N/A')}' | Doc='{doc_snippet}...'")
