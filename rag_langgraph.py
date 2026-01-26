import os
from dotenv import load_dotenv

load_dotenv()
import glob
import pickle
from datetime import datetime, timedelta
from pypdf import PdfReader
from tqdm import tqdm

from tqdm import tqdm

from embeddings import embeddings

# -----------------------------
# Configuration
# -----------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CHROMA_DB_DIR = os.path.join(PROJECT_DIR, "chroma_patents")
CONVERSATION_MEMORY_DIR = os.path.join(PROJECT_DIR, "conversation_memory")
MEMORY_RETENTION_DAYS = 7
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
STREAMING = False  # Set True for streaming output
LLM_MODEL = "gemini-2.0-flash-lite"  # Replace with your desired Gemini model

os.makedirs(CHROMA_DB_DIR, exist_ok=True)
os.makedirs(CONVERSATION_MEMORY_DIR, exist_ok=True)

# -----------------------------
# Initialize embeddings + ChromaDB
# -----------------------------


import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE

chroma_client = chromadb.PersistentClient(
    path=CHROMA_DB_DIR,
    settings=Settings(),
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
# Gemini LLM call
# -----------------------------

import os
import requests

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
print(f"[WARN] GEMINI_API_KEY: {GEMINI_API_KEY}")
MODEL = "gemini-2.0-flash"  # Use the exact model name you tested

def call_gemini(prompt: str, max_output_tokens: int = 4096) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Content-Type": "application/json"
    }
    body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ],
        "generationConfig": {
            "maxOutputTokens": max_output_tokens
        }
    }

    response = requests.post(url, headers=headers, json=body)
    response.raise_for_status()
    data = response.json()

    # Extract text from first candidate
    candidates = data.get("candidates", [])
    if not candidates:
        return ""
    first_candidate = candidates[0]
    parts = first_candidate.get("content", {}).get("parts", [])
    text = "".join([p.get("text", "") for p in parts])
    return text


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
    3. Perform vector search (high recall).
    4. Rerank results (high precision).
    """
    query = state["input"]
    print(f"--- RETRIEVE: {query} ---")
    
    # Embedding
    embedding_query = embeddings.embed_query(query)
    
    # Detect intent
    target_sections = find_target_section(query)
    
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
    
    # Extract docs for reranking
    docs = results['documents'][0] if results['documents'] else []
    metas = results['metadatas'][0] if results['metadatas'] else []
    
    # --- Check for missing documents (ONLY if sources weren't filtered out by user) ---
    missing_doc_note = ""
    if target_sections and not target_sources:
        found_sources = set(m.get('source') for m in metas)
        missing = set(all_sources) - found_sources
        if missing:
             missing_list = ", ".join(sorted(missing))
             print(f"[WARN] No section '{target_sections}' found for documents: {missing_list}")
             missing_doc_note = f"\n\n[SYSTEM NOTE]: The following documents did not contain the requested section ({target_sections}): {missing_list}. Please explicitly state this in the answer."

    if not docs:
         msg = f"No documents found for sections: {target_sections}"
         if target_sources:
             msg += f" in sources: {target_sources}"
         print(f"[WARN] {msg}")
         state["context"] = msg + "."
         return state
    
    # 2. Rerank Phase
    print(f"[INFO] Reranking {len(docs)} documents using FlashRank...")
    
    # Prepare data for FlashRank
    passages = [
        {"id": str(i), "text": doc, "meta": metas[i]} 
        for i, doc in enumerate(docs)
    ]
    
    rerank_request = RerankRequest(query=query, passages=passages)
    reranked_results = reranker.rerank(rerank_request)
    
    # Keep only Top N (Precision Phase)
    top_results = reranked_results[:25]
    print(f"[INFO] Selected top {len(top_results)} most relevant chunks.")
    
    # Reconstruct robust context
    context_parts = []
    for r in top_results:
        source = r.get("meta", {}).get("source", "Unknown")
        text = r.get("text", "")
        context_parts.append(f"{text} [[Source: {source}]]")
    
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
    # Retrieve relevant documents
    # The original query_patents function's retrieval logic is now encapsulated in the 'retrieve' node.
    # For this example, we'll simulate the state passing.
    initial_state = AgentState(input=query)
    retrieved_state = retrieve(initial_state)
    
    context_text = retrieved_state.get("context", "")
    target_sections = find_target_section(query) # Re-run to get target_sections for prompt

    if not context_text.strip():
        print(f"\n[ERROR] No relevant information found in the section(s): {target_sections}")
        print("Possible causes:\n1. The documents don't have this section.\n2. Ingestion didn't detect the headers correctly.\n3. You need to re-ingest the PDFs.")
        return

    # Generate answer
    prompt = f"""You are a patent expert. 
    User is asking about specific content from the patent.
    
    Context (Filtered by Section Headers: {target_sections if target_sections else 'All'}):
    {context_text}
    
    Question:
    {query}
    
    Answer instructions:
    1. Provide a COMPLETE summary for every unique patent found in the context.
    2. Start each summary with the Patent Number/Filename.
    3. CITE sources using '[[Source: filename]]'.
    4. DO NOT CUT OFF mid-sentence. If you are running out of space, write shorter complete sentences.
    5. PROVIDE ONLY THE SUMMARIES (No intro/outro).
    """
    
    answer = call_gemini(prompt)

    # Save conversation
    conversations = load_conversations().get(
        os.path.join(CONVERSATION_MEMORY_DIR, f"{session_id}.pkl"), []
    )
    conversations.append({"query": query, "answer": answer})
    save_conversation(session_id, conversations)

    print(f"\nAnswer:\n{answer}\n")
    # For debugging, you can uncomment the lines below:
    # for i, doc in enumerate(docs):
    #     print(f"Context {i+1}: {doc[:500]}...\n")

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
        # Use the imported function from patent_ingestion.py
        ingest_patents(args.ingest_folder)

    else:
        repl(session_id=args.session_id)
