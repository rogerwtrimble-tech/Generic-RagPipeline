# Legacy Code

This directory contains older versions of the RAG pipeline code that have been superseded by the `packages/` architecture.

## Files Description

- **`rag_langgraph.py`**: Previous monolithic main script for the RAG pipeline. Replaced by `app.py` and the `packages/` modular structure.
- **`enhanced_rag_langgraph.py`**: An intermediate version of the RAG script with some enhancements, but still pre-dating the full package refactor.
- **`donottouch_rag_langgraph.py`**: An older, stable version of the script kept for reference.
- **`patent_ingestion.py`** & **`patent_ingestion_v2.py`**: Old ingestion scripts. Now replaced by `packages/ingestion_gateway`.
- **`embeddings.py`**: Old embedding logic. Now replaced by `packages/embedding_gateway`.
- **`llm_summary_helper.py`**: Helper script used by `enhanced_rag_langgraph.py`.

## Usage
These files are kept for archival purposes. The active project entry point is `app.py` in the root directory.
