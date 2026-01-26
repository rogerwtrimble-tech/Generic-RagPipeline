# Legal Patent RAG Demo

This project implements a **Retrieval-Augmented Generation (RAG)** system designed for semantic searching and querying of patent documents. It allows users to ingest PDF patent files, store them in a vector database, and ask natural language questions to retrieve relevant technical answers using Google's Gemini LLM.

## 🧠 How It Works

The system operates in two main phases:

1.  **Ingestion Phase**:
    *   PDF documents are loaded from a standard folder.
    *   Text is extracted and split into chunks.
    *   A local embedding model (`nlpaueb/legal-bert-base-uncased-v1`) converts text into vector embeddings.
    *   Embeddings and metadata are stored in a persistent **ChromaDB** vector store.

2.  **Query Phase (RAG)**:
    *   User asks a question via the command line interface (REPL).
    *   The question is embedded into the same vector space.
    *   ChromaDB retrieves the top most similar document chunks ("contexts").
    *   These contexts are injected into a prompt sent to **Gemini 2.0 Flash**.
    *   The model generates an answer based strictly on the retrieved legal text.
    *   Conversation history is maintained locally for context-aware follow-ups.

---

## 📂 Project Structure

*   `rag_langgraph.py`: **Main Entry Point**. Handles both ingestion and querying logic.
*   `chroma_patents/`: Directory where the vector database stores its index.
*   `conversation_memory/`: Directory storing user session history (pickled Python objects).
*   `patents/`: Default folder to place your PDF files for ingestion.
*   `.env`: Configuration file for API keys.
*   `requirements.txt`: List of Python dependencies.

---

## 🚀 Getting Started

### 1. Prerequisites
*   **Python 3.13** (Recommended)
*   **Ollama**: Install from [ollama.com](https://ollama.com/).
*   **Local Models**: Download the required models:
    ```bash
    ollama run llama3.2:3b
    ```

### 2. Installation

Clone the repo and set up your environment:

```bash
# Create and activate virtual environment
python -m venv ragenv
.\ragenv\Scripts\activate

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configuration

The system is now configured to use a local **SLM (Small Language Model)** via Ollama to ensure privacy and offline capability.

1. Ensure Ollama is running (`http://localhost:11434`).
2. The current model is set to `llama3.2:3b` in the code.
3. No API key is required for the local SLM, but the Gemini implementation remains in the code as a commented-out option.

---

## 🏃‍♂️ Execution Flow

### Step 1: Ingest Data (First Run or Model Change)
**Important:** We are using the `nlpaueb/legal-bert-base-uncased-v1` model for superior legal document understanding. If you have an existing vector database from a valid previous run, you must delete the `./chroma_patents` folder before re-running ingestion.

**Command:**
```bash
# Clean up old DB if necessary
rm -rf ./chroma_patents

# Ingest
python3 rag_langgraph.py --ingest-folder ./patents
```
*   *What happens:* The script scans the folder, reads every PDF, calculates embeddings, and saves them to `./chroma_patents`.

### Step 2: Run Search (REPL)
Once ingestion is complete, start the interactive search loop.

**Command:**
```bash
python3 rag_langgraph.py
```
*   *What happens:* You will see a `Query>` prompt. Type any question related to your patents.
*   *Example:* "What serves as the pivot for the main lever?" or "Explain the claims regarding the spring mechanism."

**Optional: Private Sessions**
To keep your conversation history separate:
```bash
python3 rag_langgraph.py --session-id research_project_alpha
```

---

## 🛠 Key Code Logic (`rag_langgraph.py`)

*   **`HFEmbeddingsWrapper`**: Handles the conversion of text to vectors using HuggingFace models locally.
*   **`ingest_patents(folder)`**: Iterates through PDFs, cleans text, and adds to the vector store.
*   **`query_patents(query)`**:
    1.  Embeds the input query.
    2.  Searches ChromaDB for relevant content.
    3.  Constructs a prompt with the retrieved evidence.
    4.  Calls `call_gemini` to respond.
*   **`save/load_conversation`**: Simple file-based persistence for chat history.
