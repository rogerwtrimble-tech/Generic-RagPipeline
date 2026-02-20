import os
import glob
import pickle
import logging
import time
import json
from dotenv import load_dotenv

load_dotenv()
from datetime import datetime, timedelta
from pypdf import PdfReader
from tqdm import tqdm
import requests
import pandas as pd

from tqdm import tqdm

from embeddings import embeddings

# -----------------------------
# Logging & Reporting Setup
# -----------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SummaryReport:
    """Helper to collect and save performance metrics for each query."""
    def __init__(self, model):
        self.stats = {
            "query": "",
            "start_time": "",
            "end_time": "",
            "total_duration_sec": 0,
            "retrieval_duration_sec": 0,
            "rerank_duration_sec": 0,
            "llm_duration_sec": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "model": model,
            "sections_detected": []
        }
        self.start_ts = 0

    def start(self, query):
        self.stats["query"] = query
        self.stats["start_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.start_ts = time.time()
        logger.info(f"--- START REQUEST: {query} ---")

    def end(self, report_dir):
        duration = time.time() - self.start_ts
        self.stats["total_duration_sec"] = round(duration, 2)
        self.stats["end_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Save to file
        os.makedirs(report_dir, exist_ok=True)
        filename = f"SummaryReport_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        path = os.path.join(report_dir, filename)
        with open(path, "w") as f:
            json.dump(self.stats, f, indent=4)
        
        logger.info(f"--- RESPONSE OUT (Total Time: {self.stats['total_duration_sec']}s) ---")
        logger.info(f"Summary Report saved: {path}")

# Global report instance for sharing across nodes
current_report = None

# -----------------------------
# Configuration
# -----------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CHROMA_DB_DIR = os.path.join(PROJECT_DIR, "chroma_patents")
PARQUET_DIR = os.path.join(PROJECT_DIR, "patents_store")
CONVERSATION_MEMORY_DIR = os.path.join(PROJECT_DIR, "conversation_memory")
MEMORY_RETENTION_DAYS = 7
STREAMING = os.getenv("STREAMING", "False").lower() == "true"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
REPORTS_DIR = os.getenv("REPORTS_DIR", os.path.join(PROJECT_DIR, "reports"))

os.makedirs(CHROMA_DB_DIR, exist_ok=True)
os.makedirs(CONVERSATION_MEMORY_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# -----------------------------
# Initialize embeddings + ChromaDB
# -----------------------------


import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE

chroma_client = chromadb.PersistentClient(
    path=CHROMA_DB_DIR,
    settings=Settings(anonymized_telemetry=False),
    tenant=DEFAULT_TENANT,
    database=DEFAULT_DATABASE,
)



vectordb = chroma_client.get_or_create_collection(name="patents")


# -----------------------------
# Patent ingestion
# -----------------------------
# -----------------------------
# Patent ingestion
# -----------------------------
# Imported from patent_ingestion.py to ensure consistent chunking/embedding logic
# Imported from patent_ingestion.py to ensure consistent chunking/embedding logic
from patent_ingestion_v2 import ingest_patents, PATENT_SECTIONS

# -----------------------------
# Conversation memory
# -----------------------------
def save_conversation(session_id, conversation):
    path = os.path.join(CONVERSATION_MEMORY_DIR, f"{session_id}.pkl")
    with open(path, "wb") as f:
        pickle.dump({"timestamp": datetime.now(), "conversation": conversation}, f)

def load_conversations():
    conversations = {}
    cutoff = datetime.now() - timedelta(days=MEMORY_RETENTION_DAYS)
    for file in glob.glob(os.path.join(CONVERSATION_MEMORY_DIR, "*.pkl")):
        with open(file, "rb") as f:
            data = pickle.load(f)
            if data["timestamp"] > cutoff:
                conversations[file] = data["conversation"]
    return conversations

# -----------------------------
# Local SLM (Ollama) call
# -----------------------------

def call_llm(prompt: str, max_output_tokens: int = 8192) -> str:
    """
    Calls local SLM (Ollama) for generation and tracks token usage/cost.
    num_ctx set to 32768 to leverage model capacity and avoid truncation errors (observed 4224+).
    """
    logger.info("Calling local SLM (Ollama)...")
    start_llm = time.time()
    
    payload = {
        "model": LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_output_tokens,
            "num_ctx": 32768  # Increased context window to prevent truncation
        }
    }
    
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        
        # Actual response text
        content = data.get("response", "")
        
        # Token usage properties from Ollama
        input_tokens = data.get("prompt_eval_count", 0)
        output_tokens = data.get("eval_count", 0)
        
        # Use accurate approximation (heuristic) if counts are missing
        if input_tokens == 0:
            input_tokens = len(prompt) // 4
        if output_tokens == 0:
            output_tokens = len(content) // 4
            
        
        llm_duration = round(time.time() - start_llm, 2)
        if current_report:
            current_report.stats["llm_duration_sec"] = llm_duration
            current_report.stats["input_tokens"] = input_tokens
            current_report.stats["output_tokens"] = output_tokens

        # Log out usage and costs
        print(f"\n[USAGE REPORT]")
        print(f"Tokens: {input_tokens} (Prompt) + {output_tokens} (Response) = {input_tokens + output_tokens} Total")
        print(f"LLM Duration: {llm_duration}s")
        
        return content
    except Exception as e:
        logger.error(f"Error calling local SLM: {e}")
        return f"Error calling local SLM: {str(e)}"



import re

# -----------------------------
# Query patents
# -----------------------------
def find_target_section(query: str):
    """
    Heuristic to map query keywords to specific patent sections.
    Returns a list of ALL potential section names to filter by (using $in).
    """
    q = query.upper()
    
    # Map regex patterns to standard headers
    # We use explicit word boundaries matching (\b) to avoid substring matches like "SUMMARIZE" triggering "SUMMARY"
    mappings = {
        r"\bABSTRACT\b": ["ABSTRACT"],
        r"\bBACKGROUND\b": ["BACKGROUND", "BACKGROUND OF THE INVENTION"],
        r"\bSUMMARY\b": ["SUMMARY", "SUMMARY OF THE INVENTION", "BRIEF SUMMARY", "BRIEF SUMMARY OF THE INVENTION"],
        r"\bCLAIMS\b": ["CLAIMS", "WHAT IS CLAIMED"],
        r"\bDRAWINGS?\b": ["BRIEF DESCRIPTION OF THE DRAWINGS"],
        r"\bDETAILED\b": [
            "DETAILED DESCRIPTION", 
            "DETAILED DESCRIPTION OF THE INVENTION", 
            "DETAILED DESCRIPTION OF THE PREFERRED EMBODIMENTS", 
            "PREFERRED EMBODIMENTS",
            "DETALED DESCRIPTION",  # Typos 
            "DESCRIPTION OF THE PREFERRED EMBODIMENTS",
            "DESCRIPTION OF THE PREFERRED EMBODIMENT"
        ]
    }

    found_headers = []
    
    # Check explicitly defined mappings first
    for pattern, valid_headers in mappings.items():
        if re.search(pattern, q):
            # Add all known headers for this semantic section
            found_headers.extend(valid_headers)
            
    if found_headers:
        # Deduplicate
        return list(set(found_headers))
        
def get_all_sources(collection):
    """Retrieve all unique source filenames from the DB."""
    # This is a bit expensive for large DBs but fine for 3 files.
    # ideally we cache this or use a separate metadata store.
    all_data = collection.get(include=['metadatas'])
    sources = set()
    for m in all_data['metadatas']:
         if m and 'source' in m:
             sources.add(m['source'])
    return list(sources)

def find_target_source(query: str, available_sources: list):
    """
    Detect if the user is asking for a specific document.
    """
    q = query.upper()
    found_sources = []
    
    for source in available_sources:
        # Check for filename (e.g. US7620655.pdf) or just the ID (US7620655)
        # We start with strict filename match
        if source.upper() in q:
            found_sources.append(source)
        else:
            # Check ID only
            root_name = os.path.splitext(source)[0].upper()
            if root_name in q:
                 found_sources.append(source)
                 
    if found_sources:
        return list(set(found_sources))
    return None

# -----------------------------
# LangGraph Nodes
# -----------------------------

# Define a simple AgentState for demonstration purposes, as it's used in the new retrieve function
# In a full LangGraph setup, this would be more complex.
class AgentState(dict):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__dict__ = self

def retrieve(state: AgentState):
    """
    Retrieve documents from ChromaDB based on the query.
    1. Detect if the user wants specific sections (e.g. 'abstract').
    2. Detect if the user wants specific documents.
    3. Perform vector search (high recall) to get IDs.
    4. *NEW* Fetch actual text from Parquet using IDs.
    5. Rerank results (high precision).
    """
    query = state["input"]
    logger.info(f"Retrieving documents for query: {query}")
    start_retrieval = time.time()
    
    # Embedding
    embedding_query = embeddings.embed_query(query)
    
    # Detect intent
    target_sections = find_target_section(query)
    if current_report:
        current_report.stats["sections_detected"] = target_sections
    
    # Detect Source
    all_sources = get_all_sources(vectordb)
    target_sources = find_target_source(query, all_sources)
    
    # Initial retrieval count (High Recall Phase)
    # We fetch potentially 50-100 items to cast a wide net, then rerank down to top 10
    retrieval_limit = 150
    
    where_clause = None
    
    # Construct Filter
    filters = []
    if target_sections:
        print(f"[INFO] Detected intent for sections: {target_sections}")
        filters.append({"section": {"$in": target_sections}})
        
    if target_sources:
        print(f"[INFO] Detected intent for sources: {target_sources}")
        filters.append({"source": {"$in": target_sources}})
        
    if len(filters) == 1:
        where_clause = filters[0]
    elif len(filters) > 1:
        where_clause = {"$and": filters}
    
    if where_clause:
        print(f"[INFO] Applying filter: {where_clause}")

    results = vectordb.query(
        query_embeddings=[embedding_query],
        n_results=retrieval_limit,
        where=where_clause
    )
    retrieval_duration = round(time.time() - start_retrieval, 2)
    if current_report:
        current_report.stats["retrieval_duration_sec"] = retrieval_duration
    
    logger.info(f"Retrieval step completed in {retrieval_duration}s")
    
    # Extract docs for reranking
    # Chroma now returns empty strings in 'documents'. We must fetch from Parquet using IDs and Source.
    
    # Results structure:
    # results['ids'][0] -> list of IDs
    # results['metadatas'][0] -> list of dicts
    
    retrieved_ids = results['ids'][0] if results['ids'] else []
    retrieved_metas = results['metadatas'][0] if results['metadatas'] else []
    
    # --- Check for missing documents (ONLY if sources weren't filtered out by user) ---
    missing_doc_note = ""
    if target_sections and not target_sources:
        found_sources = set(m.get('source') for m in retrieved_metas)
        missing = set(all_sources) - found_sources
        if missing:
             missing_list = ", ".join(sorted(missing))
             print(f"[WARN] No section '{target_sections}' found for documents: {missing_list}")
             missing_doc_note = f"\n\n[SYSTEM NOTE]: The following documents did not contain the requested section ({target_sections}): {missing_list}. Please explicitly state this in the answer."

    if not retrieved_ids:
         msg = f"No documents found for sections: {target_sections}"
         if target_sources:
             msg += f" in sources: {target_sources}"
         print(f"[WARN] {msg}")
         state["context"] = msg + "."
         return state
         
    # --- Fetch Text from Parquet ---
    logger.info("Hydrating text from Parquet storage...")
    start_hydration = time.time()
    
    # 1. Group IDs by source file to minimize Parquet reads
    ids_by_source = {}
    meta_by_id = {} # To keep track of metadata for reranking
    
    for rid, rmeta in zip(retrieved_ids, retrieved_metas):
        src = rmeta.get('source')
        if not src: 
            continue
        if src not in ids_by_source:
            ids_by_source[src] = []
        ids_by_source[src].append(rid)
        meta_by_id[rid] = rmeta

    docs = [] # Will contain the text strings
    metas = [] # Will contain the corresponding metadata
    
    for src_file, ids in ids_by_source.items():
        pq_path = os.path.join(PARQUET_DIR, f"{src_file}.parquet")
        if not os.path.exists(pq_path):
            logger.error(f"[ERROR] Parquet file not found: {pq_path}")
            continue
            
        try:
            # Load parquet
            df = pd.read_parquet(pq_path)
            # Filter by IDs
            matched_rows = df[df['id'].isin(ids)]
            
            for _, row in matched_rows.iterrows():
                docs.append(row['text'])
                # Re-attach metadata from Chroma (most reliable source for consistent metadata structure)
                # We could also reconstruct it from row['section'] and row['source']
                metas.append(meta_by_id.get(row['id'], {}))
                
        except Exception as e:
            logger.error(f"Failed to read/filter parquet {pq_path}: {e}")

    hydration_duration = round(time.time() - start_hydration, 2)
    logger.info(f"Hydration completed in {hydration_duration}s. Retrieved {len(docs)} full text chunks.")

    # 2. Rerank Phase
    logger.info(f"Reranking {len(docs)} documents using FlashRank...")
    start_rerank = time.time()
    
    # Prepare data for FlashRank
    passages = [
        {"id": str(i), "text": doc, "meta": metas[i]} 
        for i, doc in enumerate(docs)
    ]
    
    rerank_request = RerankRequest(query=query, passages=passages)
    reranked_results = reranker.rerank(rerank_request)
    
    rerank_duration = round(time.time() - start_rerank, 2)
    if current_report:
        current_report.stats["rerank_duration_sec"] = rerank_duration
    logger.info(f"Reranking completed in {rerank_duration}s")
    
    # Keep only Top N (Precision Phase)
    top_results = reranked_results[:25]
    print(f"[INFO] Selected top {len(top_results)} most relevant chunks.")
    
    # Reconstruct robust context - Group by Source to ensure one summary per document
    grouped_context = {}
    for r in top_results:
        source = r.get("meta", {}).get("source", "Unknown")
        text = r.get("text", "")
        if source not in grouped_context:
            grouped_context[source] = []
        grouped_context[source].append(text)
    
    context_parts = []
    for source, texts in grouped_context.items():
        # Combine all chunks for this source into one block
        combined_text = "\n".join(texts)
        context_parts.append(f"### SOURCE: {source}\n{combined_text}\n---")
    
    state["context"] = "\n\n".join(context_parts) + missing_doc_note
    return state

# -----------------------------
# Reranker Initialization
# -----------------------------
# Reranking Enabled
from flashrank import Ranker, RerankRequest
# Use a lightweight, high-performance cross-encoder
reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=os.path.join(PROJECT_DIR, "flashrank_cache"))

def query_patents(query, session_id="default", n_results=10):
    global current_report
    current_report = SummaryReport(LLM_MODEL)
    current_report.start(query)
    
    # Retrieve relevant documents
    # The original query_patents function's retrieval logic is now encapsulated in the 'retrieve' node.
    # For this example, we'll simulate the state passing.
    initial_state = AgentState(input=query)
    retrieved_state = retrieve(initial_state)
    
    context_text = retrieved_state.get("context", "")
    target_sections = find_target_section(query) # Re-run to get target_sections for prompt

    if not context_text.strip():
        logger.warning(f"No relevant information found in the section(s): {target_sections}")
        print(f"\n[ERROR] No relevant information found in the section(s): {target_sections}")
        print("Possible causes:\n1. The documents don't have this section.\n2. Ingestion didn't detect the headers correctly.\n3. You need to re-ingest the PDFs.")
        current_report.end(REPORTS_DIR)
        return

    # Generate answer
    prompt = f"""You are a patent expert. 
    User is asking about specific content from the patent.
    
    Context (Filtered by Section Headers: {target_sections if target_sections else 'All'}):
    {context_text}
    
    Question:
    {query}
    
    Answer instructions:
    1. DIRECTLY answer the user's question using the provided context.
    2. If the user asks for similarities, patterns, or a comparison across documents (e.g., in the 'DETAILED DESCRIPTION'), provide a SYNTHESIZED analysis highlighting those commonalities.
    3. CLEARLY attribute technical facts or features to their specific source using '[[Source: filename]]'.
    4. If specific documents are discussed individually, use the Patent Number/Filename as a sub-header.
    5. DO NOT PROVIDE meta-commentary (e.g., "Based on the context provided", "Here is your analysis").
    6. ENSURE the tone is technical and expert-level.
    7. DO NOT CUT OFF mid-sentence.
    """
    
    answer = call_llm(prompt)

    # Save conversation
    conversations = load_conversations().get(
        os.path.join(CONVERSATION_MEMORY_DIR, f"{session_id}.pkl"), []
    )
    conversations.append({"query": query, "answer": answer})
    save_conversation(session_id, conversations)

    print(f"\nAnswer:\n{answer}\n")
    
    current_report.end(REPORTS_DIR)

# -----------------------------
# REPL
# -----------------------------
def repl(session_id="default"):
    print("Patent RAG REPL (no DSPy)")
    while True:
        q = input("Query> ").strip()
        if q.lower() in ("exit", "quit"):
            print("bye")
            break
        query_patents(q, session_id=session_id)

# -----------------------------
# Command-line interface
# -----------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest-folder", type=str, help="Folder with patent PDFs")
    parser.add_argument("--session-id", type=str, default="default")
    args = parser.parse_args()

    if args.ingest_folder:
        logger.info(f"Starting ingestion from folder: {args.ingest_folder}")
        start_ingest = time.time()
        # Use the imported function from patent_ingestion.py
        ingest_patents(args.ingest_folder)
        logger.info(f"Ingestion completed in {round(time.time() - start_ingest, 2)}s")

    else:
        repl(session_id=args.session_id)
