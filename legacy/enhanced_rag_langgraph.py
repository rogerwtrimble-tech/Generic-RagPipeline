# enhanced_rag_langgraph.py
import os
import logging
from pathlib import Path
import argparse

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from patent_ingestion import ingest_patents  # your ingestion helper
from llm_summary_helper import summarize_documents  # LLM summarization helper

# -------------------------
# Config & Logging
# -------------------------
PROJECT_DIR = Path(__file__).parent
CHROMA_DB_DIR = PROJECT_DIR / "chroma_patents"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("enhanced_rag")

# -------------------------
# ChromaDB client init
# -------------------------
def init_chromadb_client(persist_path: Path):
    """
    Initialize persistent Chroma client (v1.0+)
    """
    try:
        client = chromadb.Client(Settings(persist_directory=str(persist_path), anonymized_telemetry=False))
        collection = client.get_or_create_collection("patents")
        logger.info(f"Chroma client initialized at: {persist_path}")
        return client, collection
    except Exception as e:
        logger.error("Failed to initialize Chroma client:", exc_info=True)
        raise

# -------------------------
# LLM query helpers
# -------------------------
def retrieve_candidates(query_text, top_k=5):
    """
    Retrieve top-k relevant chunks from Chroma DB.
    """
    # Use the same embedding model as ingestion
    embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    q_emb = embed_model.encode(query_text).tolist()

    results = vectordb.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return list(zip(docs, metas, distances))

def query(text, top_k=5):
    candidates = retrieve_candidates(text, top_k=top_k)
    if not candidates:
        logger.info("No document chunks found for the query.")
        return "No document chunks available for summarization."

    # Filter chunks by Detailed Description section
    filtered = [(d, m, dist) for d, m, dist in candidates if m.get("section", "").upper() == "DETAILED DESCRIPTION"]
    if not filtered:
        logger.info("No chunks found under 'Detailed Description' section.")
        return "No 'Detailed Description' chunks found."

    docs_to_summarize = [d for d, m, dist in filtered]

    # Summarize with LLM helper
    summary = summarize_documents(docs_to_summarize)
    return summary

# -------------------------
# REPL
# -------------------------
def repl(session_id="default"):
    logger.info(f"Starting interactive session (session_id={session_id}). Type 'exit' to quit.")
    while True:
        try:
            q = input("Query> ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            res = query(q)
            print("\n--- LLM Summary ---\n")
            print(res, "\n")
        except KeyboardInterrupt:
            break

# -------------------------
# Main CLI
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-folder", type=str, help="Folder with patent PDFs to ingest")
    parser.add_argument("--session-id", type=str, default="default")
    args = parser.parse_args()

    chroma_client, vectordb = init_chromadb_client(CHROMA_DB_DIR)

    # Ingest if requested
    if args.ingest_folder:
        logger.info(f"Starting patent ingestion from folder: {args.ingest_folder}")
        ingest_patents(args.ingest_folder, collection=vectordb)
        if hasattr(chroma_client, "persist"):
            chroma_client.persist()
            logger.info("[OK] Chroma DB persisted to disk.")
        exit(0)

    # Otherwise launch REPL
    repl(session_id=args.session_id)
