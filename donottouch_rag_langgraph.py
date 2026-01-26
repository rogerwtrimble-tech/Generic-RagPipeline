import os
import glob
import pickle
from datetime import datetime, timedelta
import fitz  # PyMuPDF
from tqdm import tqdm

from sentence_transformers import SentenceTransformer

import requests

# -----------------------------
# Configuration
# -----------------------------
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CHROMA_DB_DIR = os.path.join(PROJECT_DIR, "chroma_patents")
CONVERSATION_MEMORY_DIR = os.path.join(PROJECT_DIR, "conversation_memory")
MEMORY_RETENTION_DAYS = 7
# GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
STREAMING = False  # Set True for streaming output
# LLM_MODEL = "gemini-2.0-flash-lite"  # Replace with your desired Gemini model
LLM_MODEL = "mistral-small"  # Local SLM via Ollama
OLLAMA_URL = "http://localhost:11434/api/generate"

os.makedirs(CHROMA_DB_DIR, exist_ok=True)
os.makedirs(CONVERSATION_MEMORY_DIR, exist_ok=True)

# -----------------------------
# Initialize embeddings + ChromaDB
# -----------------------------
class HFEmbeddingsWrapper:
    """Wrapper for sentence-transformers embeddings"""
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        return [self.model.encode(t).tolist() for t in texts]
    
    def embed_query(self, text):
        return self.model.encode(text).tolist()

embeddings = HFEmbeddingsWrapper()


import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE

chroma_client = chromadb.PersistentClient(
    path="./chroma_patents",
    settings=Settings(),
    tenant=DEFAULT_TENANT,
    database=DEFAULT_DATABASE,
)



vectordb = chroma_client.get_or_create_collection(name="patents")


# -----------------------------
# Patent ingestion
# -----------------------------
def ingest_patents(folder="./patents"):
    files = glob.glob(f"{folder}/*.pdf")
    for f in tqdm(files, desc="Ingesting PDFs"):
        doc = fitz.open(f)
        text = "".join([page.get_text() for page in doc])
        vectordb.add(
            documents=[text],
            metadatas=[{"source": os.path.basename(f)}],
            ids=[os.path.basename(f)],
            embeddings=embeddings.embed_documents([text])
        )
    print(f"Ingested {len(files)} PDFs into ChromaDB at {CHROMA_DB_DIR}")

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

def calculate_estimated_cost(input_tokens: int, output_tokens: int) -> float:
    """
    Calculates estimated cost based on Gemini 2.0 Flash rates:
    - Input: $0.10 / 1M tokens
    - Output: $0.40 / 1M tokens
    """
    input_cost = (input_tokens / 1_000_000) * 0.10
    output_cost = (output_tokens / 1_000_000) * 0.40
    return input_cost + output_cost

def call_llm(prompt: str, max_output_tokens: int = 8192) -> str:
    """
    Calls local SLM (Ollama) for generation and tracks token usage/cost.
    num_ctx set to 32768 to leverage model capacity and avoid truncation.
    """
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
            input_tokens = len(prompt) // 4  # approx 4 chars per token
        if output_tokens == 0:
            output_tokens = len(content) // 4
            
        cost = calculate_estimated_cost(input_tokens, output_tokens)
        
        # Log out usage and costs
        print(f"\n[USAGE REPORT]")
        print(f"Tokens: {input_tokens} (Prompt) + {output_tokens} (Response) = {input_tokens + output_tokens} Total")
        print(f"Estimated Cost (Gemini 2.0 Flash rates): ${cost:.6f}")
        
        return content
    except Exception as e:
        return f"Error calling local SLM: {str(e)}"

# def call_gemini(prompt: str, max_output_tokens: int = 512) -> str:
#     url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
#     headers = {
#         "x-goog-api-key": GEMINI_API_KEY,
#         "Content-Type": "application/json"
#     }
#     body = {
#         "contents": [
#             {
#                 "parts": [
#                     {"text": prompt}
#                 ]
#             }
#         ],
#         "generationConfig": {
#             "maxOutputTokens": max_output_tokens
#         }
#     }
#
#     response = requests.post(url, headers=headers, json=body)
#     response.raise_for_status()
#     data = response.json()
#
#     # Extract text from first candidate
#     candidates = data.get("candidates", [])
#     if not candidates:
#         return ""
#     first_candidate = candidates[0]
#     parts = first_candidate.get("content", {}).get("parts", [])
#     text = "".join([p.get("text", "") for p in parts])
#     return text


# -----------------------------
# Query patents
# -----------------------------
def query_patents(query, session_id="default", n_results=3):
    # Retrieve relevant documents
    embedding_query = embeddings.embed_query(query)
    results = vectordb.query(
        query_embeddings=[embedding_query],
        n_results=n_results
    )
    contexts = [doc for doc in results['documents'][0]]  # Adjust based on returned structure
    context_text = "\n\n".join(contexts)

    # Generate answer
    prompt = f"""You are a patent expert. Use ONLY the context below to answer concisely.

Context:
{context_text}

Question:
{query}

Answer:"""
    answer = call_llm(prompt)

    # Save conversation
    conversations = load_conversations().get(
        os.path.join(CONVERSATION_MEMORY_DIR, f"{session_id}.pkl"), []
    )
    conversations.append({"query": query, "answer": answer})
    save_conversation(session_id, conversations)

    print(f"\nAnswer:\n{answer}\n")
    for i, doc in enumerate(contexts):
        print(f"Context {i+1}: {doc[:500]}...\n")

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
        ingest_patents(args.ingest_folder)
    else:
        repl(session_id=args.session_id)
