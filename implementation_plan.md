# Architecture Design: Package-Based RAG Framework

## Executive Summary
This design decomposes the monolithic application into distinct, reusable **Local Packages**. Each package (`llm_gateway`, `vector_gateway`, `reranker_gateway`) is **fully self-contained**, including its own configuration file. The application acts as an **Orchestrator**, importing these packages and using their exposed interfaces.

**Architecture Decision**: We are building these as **Libraries (Python Packages)** first. This allows direct `import` usage in any Python project. If needed later, these libraries can be easily wrapped in a FastAPI service, but starting as a library offers the lowest latency and highest flexibility for team reuse.

## Directory Structure
```text
.
├── .env                        # [NEW] Global Deployment Config (Secrets + Mode)
├── packages/                   # Modular Libraries (Can be moved to separate repos)
│   ├── llm_gateway/
│   │   ├── config.yaml         # Package-specific config
│   │   ├── __init__.py         # Exports: get_llm(config_path=None)
│   │   ├── core.py             # Abstract Base Class
│   │   └── providers/ ...
│   ├── vector_gateway/
│   │   ├── config.yaml         # Package-specific config
│   │   ├── __init__.py         # Exports: get_vector_store(config_path=None)
│   │   └── providers/ ...
│   ├── embedding_gateway/
│   │   ├── config.yaml         # Package-specific config
│   │   ├── __init__.py
│   │   └── providers/ ...
│   ├── reranker_gateway/
│   │   ├── config.yaml         # Package-specific config
│   │   ├── __init__.py
│   │   └── providers/ ...
│   └── ingestion_gateway/      # Data Processing
│       └── ...
└── app.py                      # Main Orchestrator (Example Usage)
```

## 1. Global Configuration Strategy (.env)
We use `.env` for **Global Constraints** and **Secrets** that apply to the *entire environment*.
The package-level `config.yaml` files will reference these global variables using `${VAR_NAME}` syntax.

**`.env` File Content:**
```ini
# --- Global Constraints ---
GLOBAL_OFFLINE_MODE=true        # Master Switch for Offline Mode
GLOBAL_CACHE_DIR="./data/cache" # Central Cache Location

# --- Secrets ---
OPENAI_API_KEY="sk-..."
GOOGLE_API_KEY="AIza..."
WEAVIATE_API_KEY="wve-..."

# --- Optional Overrides ---
# GLOBAL_LLM_MODEL="qwen2.5:7b" 
```

## 2. Package Configuration Strategy (Hybrid)
Each package manages its own `config.yaml`, but *inherits* global behavior from `.env` via interpolation.

**Example: `packages/embedding_gateway/config.yaml`**
```yaml
active_provider: "huggingface"

huggingface:
  active: 1
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  # INHERITS from Global .env
  offline_mode: "${GLOBAL_OFFLINE_MODE:-false}" 
  cache_dir: "${GLOBAL_CACHE_DIR}/embeddings"
  device: "auto" 
  normalize_embeddings: true
```

**Example: `packages/reranker_gateway/config.yaml`**
```yaml
active_provider: "flashrank"

flashrank:
  active: 1
  model_name: "ms-marco-MiniLM-L-12-v2"
  # INHERITS from Global .env
  offline_mode: "${GLOBAL_OFFLINE_MODE:-false}"
  cache_dir: "${GLOBAL_CACHE_DIR}/flashrank"
```

**Example: `packages/llm_gateway/config.yaml`**
```yaml
active_provider: "ollama"

ollama:
  active: 1
  base_url: "http://localhost:11434"
  # Offline check isn't usually needed for Ollama (it's local http), 
  # but could be used to validation connection before throwing error.
```

## 3. Package Implementation Plan

### Package 1: `llm_gateway`
-   **Config Handling**: `get_llm(config_path=None)` loads default YAML if path not provided.
-   **Core Interface**: `LLMClient` (Abstract Base Class).
-   **Usage**:
    ```python
    from packages.llm_gateway import get_llm
    llm = get_llm() # Loads internal config.yaml
    response = llm.generate("Hello")
    ```

### Package 2: `vector_gateway`
-   **Config Handling**: `get_vector_store(config_path=None)`.
-   **Core Interface**: `VectorStore` (ABC).
-   **Usage**:
    ```python
    from packages.vector_gateway import get_vector_store
    store = get_vector_store() # Loads internal config.yaml
    store.add(documents)
    ```

### Package 3: `embedding_gateway`
-   **Config Handling**: `get_embedding_model(config_path=None)`.
-   **Core Interface**: `EmbeddingModel` (ABC).
-   **Usage**:
    ```python
    from packages.embedding_gateway import get_embedding_model
    embedder = get_embedding_model()
    vec = embedder.embed_query("search term")
    ```

### Package 4: `reranker_gateway`
-   **Config Handling**: `get_reranker(config_path=None)`.
-   **Core Interface**: `Reranker` (ABC).
-   **Usage**:
    ```python
    from packages.reranker_gateway import get_reranker
    reranker = get_reranker()
    top_docs = reranker.rerank(query, docs)
    ```

## 4. Integration Logic (`app.py`)
Because each package handles its own config, the main application code becomes very simple:

```python
from dotenv import load_dotenv
load_dotenv() # Load globals first!

from packages.llm_gateway import get_llm
from packages.vector_gateway import get_vector_store
from packages.embedding_gateway import get_embedding_model
from packages.reranker_gateway import get_reranker

# Initialize with defaults (reading their own config.yaml)
llm = get_llm()
embedder = get_embedding_model()
vector_db = get_vector_store()
reranker = get_reranker()

# Wire them together (Dependency Injection at Runtime)
vector_db.set_embedder(embedder) 

# RAG Flow
query_vec = embedder.embed_query(user_query)
initial_results = vector_db.search(query_vec, k=50)
final_results = reranker.rerank(user_query, initial_results, k=10)
response = llm.generate(...)
```

## 5. Library vs. Service (API) Decision
**Decision**: Build as **Python Libraries** first.

+   **Pros**: 
    -   **Zero Latency**: Function calls are instant; no network overhead.
    -   **Easy Debugging**: Stack traces show the exact error in the library code.
    -   **Maximum Flexibility**: Other teams can import the library and wrap it in *their own* API if they want, or use it directly in a script.
    -   **Simpler Deployment**: No need to manage 5 separate microservices (containers, ports, etc.).
+   **Cons**:
    -   Dependencies are shared (e.g., if one package needs `pydantic v1` and another needs `v2`, you have a conflict). *Mitigation*: Use standard, modern dependencies.

**Future Upgrade Path**:
If a team *needs* an API later, they can create a `service.py` that simply wraps the library:
```python
# service.py (Future work)
from fastapi import FastAPI
from packages.llm_gateway import get_llm

app = FastAPI()
llm = get_llm()

@app.post("/generate")
def generate(prompt: str):
    return {"response": llm.generate(prompt)}
```
