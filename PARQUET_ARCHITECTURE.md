# Decoupled Parquet Storage Architecture

The codebase now separates document storage (text) from the vector index (ChromaDB) for better modularity and efficiency.

## Overview

### 1. Parquet Files (The Content Store)
Each processed PDF now has a corresponding `.parquet` file in the `patents_store/` directory. These files serve as the "database of record" for the actual text content.

**File Structure:**
Each `.parquet` file contains a table with the following columns:

| Column | Description |
| :--- | :--- |
| **`id`** | A unique identifier for the text chunk (e.g., `US7620655.pdf_chunk0_abc123`). This is the key that links to the vector DB. |
| **`text`** | The full text content of the chunk. This is retrieved only when needed. |
| **`section`** | The patent section this chunk belongs to (e.g., "ABSTRACT", "CLAIMS"). |
| **`source`** | The original filename (e.g., `US7620655.pdf`). |

### 2. ChromaDB (The Vector Index)
ChromaDB is now used **exclusively** for similarity search. It stores:
- **`ids`**: The same unique IDs found in the Parquet files.
- **`embeddings`**: The numerical vector representations of the text.
- **`metadatas`**: Lightweight metadata (like `source` and `section`) to allow for pre-filtering *before* retrieval.
- **`documents`**: This field is now **empty** to save space.

## Retrieval Workflow

When you ask a question:
1.  **Vector Search**: The system queries ChromaDB to find the most relevant `ids` based on embedding similarity.
2.  **Hydration**: The system takes these `ids`, identifies which Parquet file they belong to (using the `source` metadata), and efficiently fetches the corresponding `text` from the Parquet files.
3.  **Generation**: The full text is then passed to the LLM to generate an answer.

## Benefits of Decoupled Architecture

### Scenario 1: Changing the Vector Database (e.g., Chroma → Weaviate)

If you decide to switch infrastructure (e.g., moving from local Chroma to a cloud-hosted Weaviate or Pinecone), the Parquet files act as a portable "source of truth."

*   **What you SKIP**:
    *   **PDF Parsing & OCR**: No need to re-read gigabytes of raw PDFs or re-run expensive OCR.
    *   **Chunking**: Your text is already segmented and clean.
    *   **Embedding Generation**: If you keep the same model (e.g., OpenAI `text-embedding-3-small`), you can likely export/import existing vectors or just re-embed the clean text much faster.

*   **What you DO**:
    *   Iterate through the `patents_store/` Parquet files.
    *   Push the existing `id`, `text` (optional), and vectors to the new database.

*   **Time Savings**: **High**. You avoid the most computationally expensive part of the pipeline (PDF parsing). Migration becomes a data-loading task, not a processing task.

### Scenario 2: Changing the Embedding Model (e.g., OpenAI → HuggingFace)

If you want to upgrade your model to improve search quality, your existing vectors become invalid. You must generate new ones.

*   **What you SKIP**:
    *   **PDF Parsing & OCR (The Slowest Step)**: You do NOT need to touch the raw PDFs. The clean text is ready in Parquet.
    *   **Chunking**: You can reuse the existing text chunks.

*   **What you DO**:
    *   Read the text from `patents_store/` Parquet files.
    *   Pass the text through the NEW embedding model.
    *   Upsert the new vectors into your Vector DB.

*   **Time Savings**: **Massive**.
    *   **Parsing 10,000 PDFs** might take **20+ hours** (CPU/IO bound).
    *   **Embedding 10,000 chunks** might take **2-4 hours** (GPU bound).
    *   With Parquet, you **save those 20 hours** every time you experiment with a new model. You iterate significantly faster.

## Data & Cache Locations

### 1. Project-Local Data (Inside your project folder)
These are created by your code and contained entirely within `LegalProject-QwenParquet/`.

| Component | Directory Name | Description |
| :--- | :--- | :--- |
| **Vector Index** | `chroma_patents/` | Stores the ChromaDB database (embeddings and IDs). |
| **Document Store** | `patents_store/` | Stores the full text content in Parquet files. |
| **Reranker Model** | `flashrank_cache/` | Stores the `ms-marco-MiniLM-L-12-v2` model weights downloaded by FlashRank. |
| **Chat History** | `conversation_memory/` | Stores pickled files of your chat sessions. |
| **Logs/Metrics** | `reports/` | Stores JSON summary reports of query performance. |

### 2. System-Level Cache (Outside your project folder)
These are managed by the underlying libraries (Hugging Face) and are stored in your user's home directory by default.

| Component | Default Location (Mac/Linux) | Description |
| :--- | :--- | :--- |
| **Embedding Model** | `~/.cache/huggingface/hub/` | Stores the `all-MiniLM-L6-v2` model weights used by `sentence-transformers`. |
| **Hugging Face Hub** | `~/.cache/huggingface/` | General cache for HF tokens and modules. |
