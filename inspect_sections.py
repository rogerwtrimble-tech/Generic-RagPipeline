import chromadb
from collections import defaultdict
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_DIR = os.path.join(PROJECT_DIR, "data", "chroma_db")

def inspect_sections():
    print(f"Inspecting DB at {CHROMA_DB_DIR}")
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    coll = client.get_or_create_collection("rag_collection")
    
    # Get all metadata
    data = coll.get(limit=10000)
    metas = data['metadatas']
    
    # {filename: {section_name: count}}
    stats = defaultdict(lambda: defaultdict(int))
    
    for m in metas:
        fname = m.get('source', 'UNKNOWN')
        sec = m.get('section', 'UNKNOWN')
        stats[fname][sec] += 1
        
    print("\n=== Section Statistics per File ===")
    for fname, sections in stats.items():
        print(f"\nFile: {fname}")
        sorted_secs = sorted(sections.items(), key=lambda x: x[0])
        for sec, count in sorted_secs:
            print(f"  - {sec}: {count} chunks")

if __name__ == "__main__":
    inspect_sections()
