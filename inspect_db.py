
import chromadb
from packages.vector_gateway.providers.chroma import ChromaStore

# Direct DB inspection
client = chromadb.PersistentClient(path="./data/chroma_db")
collection = client.get_collection("rag_collection")

count = collection.count()
print(f"Total chunks in DB: {count}")

# Get all metadata
results = collection.get(include=["metadatas"])
metadatas = results["metadatas"]

# Count by source
sources = {}
for m in metadatas:
    s = m.get("source", "unknown")
    sources[s] = sources.get(s, 0) + 1

print("\nChunks per source:")
for s, c in sources.items():
    print(f"- {s}: {c} chunks")
