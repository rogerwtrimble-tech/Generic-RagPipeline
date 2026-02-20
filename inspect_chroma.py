# inspect_chroma.py
import chromadb
from chromadb.config import Settings
from collections import Counter, defaultdict

from pathlib import Path
CHROMA_DB_DIR = str(Path(__file__).parent / "data" / "chroma_db")
print("Inspecting Chroma DB at:", CHROMA_DB_DIR)

def init_client():
    client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
    return client.get_or_create_collection("rag_collection")

coll = init_client()

data = coll.get()

docs = data.get("documents") or []
metas = data.get("metadatas") or []
ids = data.get("ids") or []

print("Total chunks:", len(docs))

file_counts = Counter()
section_counts = Counter()
file_examples = defaultdict(list)

for i, m in enumerate(metas):
    fn = m.get("file") or "UNKNOWN"
    sec = m.get("section") or "UNKNOWN"
    file_counts[fn] += 1
    section_counts[sec] += 1
    if len(file_examples[fn]) < 2:
        file_examples[fn].append({"id": ids[i], "section": sec})

print("Files and chunk counts:")
for fn, count in file_counts.items():
    print(f" - {fn}: {count} chunks; examples: {file_examples[fn]}")

print("Section counts:", dict(section_counts))

print("\nSample document text (first 2 chunks):")
for i, d in enumerate(docs[:2]):
    print("---- chunk", i, "----")
    print(d[:800].replace("\n"," ") + "...\n")
