# Legal Patent RAG Pipeline

A robust, offline-capable Retrieval-Augmented Generation (RAG) system for querying patent documents. This project uses a modular package-based architecture with local LLMs (Ollama) to ensure data privacy and zero external data leakage.

## 🚀 Key Features
*   **100% Offline Capable**: Runs entirely on your local machine with `GLOBAL_OFFLINE_MODE`.
*   **Modular Architecture**: Logic split into `llm_gateway`, `vector_gateway`, `embedding_gateway`, and `reranker_gateway`.
*   **Local LLM**: Uses **Qwen3** via Ollama for generation.
*   **Advanced Retrieval**: Hybrid search using **ChromaDB** (Vector) + **FlashRank** (Reranking).
*   **Data Privacy**: Zero bytes sent to the cloud.

---

## 📂 Project Structure

```text
.
├── app.py                      # Main Entry Point (Ingest & Query)
├── .env                        # Global Configuration (Offline Switch)
├── packages/                   # Modular Logic
│   ├── llm_gateway/            # Handles Ollama/LLM connections
│   ├── vector_gateway/         # Handles ChromaDB
│   ├── embedding_gateway/      # Handles HuggingFace Embeddings
│   ├── reranker_gateway/       # Handles FlashRank Reranking
│   └── ingestion_gateway/      # Handles PDF Processing
├── patents/                    # Put your PDF files here
├── data/                       # Stores the local database & cache
└── legacy/                     # Old scripts (rag_langgraph.py, etc.)
```

---

## 🛠️ Quick Start

### 1. Prerequisites
*   **Python 3.13+**
*   **Ollama**: [Download & Install](https://ollama.com/)
*   **Pull Model**: `ollama pull qwen3`

### 2. Installation
```bash
# Create virtual env
python -m venv ragpipeenv
source ragpipeenv/bin/activate  # or .\ragpipeenv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

### 3. Usage

#### Step 1: Ingest Patents
Place your PDF files in the `patents/` directory.
```bash
python app.py ingest --file patents/
```
*This processes the PDFs, creates embeddings, and builds the local ChromaDB index.*

#### Step 2: Query (Chat)
Ask questions about your documents.
```bash
python app.py query --query "What is the primary claim of patent 7620655?"
```

---

## 🔒 Offline Mode (Air-Gapped)

This system is designed to run without an internet connection.

1.  **Configure `.env`**:
    Open the `.env` file and set the global switch:
    ```ini
    GLOBAL_OFFLINE_MODE=true
    ```

2.  **Verify**:
    Disconnect your internet. Run a query. It will function 100% locally using cached models.

> **Note**: You must run the system *once* while online (or manually download models) to populate the local cache (`~/.cache/huggingface` and `data/cache`).

---

## 🔧 Configuration

Each package has its own `config.yaml` in `packages/<package_name>/config.yaml`.
However, they all inherit from the **Global `.env`** file.

*   **To change LLM**: Edit `packages/llm_gateway/config.yaml` (default: `qwen3`).
*   **To change Embeddings**: Edit `packages/embedding_gateway/config.yaml`.

---

## 📦 Modular Package Reuse

The `packages/` directory is designed to be **portable**. You can use these packages in other projects without the rest of this repo.

### Example: Using `llm_gateway` in another project

1.  **Copy**: Copy the `packages/llm_gateway` folder to your new project.
2.  **Install Requirements**: Ensure `requests` (for Ollama) or `openai` are installed.
3.  **Configure**:
    *   The package does **NOT** require the root `.env` file.
    *   It uses standard **Environment Variables** (e.g., `OPENAI_API_KEY`).
    *   You can set these variables in your system, your own `.env`, or Docker container.

```python
# In your other project's main.py
from packages.llm_gateway import get_llm

# It will automatically find OPENAI_API_KEY from your environment
llm = get_llm()
response = llm.generate("Hello world")
```

