import os
import glob
import time
import logging
import argparse

import pandas as pd
from dotenv import load_dotenv

# Load global environment variables first
load_dotenv()

from packages.llm_gateway import get_llm, LLMError
from packages.vector_gateway import get_vector_store
from packages.embedding_gateway import get_embedding_model
from packages.reranker_gateway import get_reranker
from packages.ingestion_gateway import process_file

logger = logging.getLogger(__name__)

# --- System prompt separated from user input (§1.5 prompt injection mitigation) ---
SYSTEM_PROMPT = (
    "You are a precise document analyst. You will be given context from multiple documents.\n"
    "Instructions:\n"
    "1. Identify ALL distinct documents found in the context (look for 'Source:' headers).\n"
    "2. Provide a specific answer/summary for EACH document identified.\n"
    "3. Use the actual Filename/Source ID as the bullet/header "
    "(e.g., '**US7620655.pdf**'). DO NOT use 'Document 1', 'Document 2'.\n"
    "4. Do not omit any document."
)


def main():
    parser = argparse.ArgumentParser(description="Generic RAG Pipeline")
    parser.add_argument("command", choices=["ingest", "query"], help="Command to run")
    parser.add_argument("--query", "-q", help="Query string")
    parser.add_argument("--file", "-f", help="File to ingest")
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING, ERROR)")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("--- Initializing Gateways ---")
    
    # Initialize components
    try:
        embedder = get_embedding_model()
        logger.info("Embedding Model: %s", embedder.__class__.__name__)
        
        vector_store = get_vector_store(embedding_model=embedder)
        logger.info("Vector Store: %s", vector_store.__class__.__name__)
        
        reranker = get_reranker()
        logger.info("Reranker: %s", reranker.__class__.__name__)
        
        llm = get_llm()
        logger.info("LLM Client: %s", llm.__class__.__name__)
        
    except Exception as e:
        logger.error("Initialization failed: %s", e)
        return

    # Constants
    PARQUET_DIR = os.path.join(os.getcwd(), "data", "patents_store")
    os.makedirs(PARQUET_DIR, exist_ok=True)

    if args.command == "ingest":
        if not args.file:
            logger.error("Please provide a file to ingest with --file")
            return
            
        logger.info("--- Ingesting %s ---", args.file)
        try:
            files = [args.file]
            if os.path.isdir(args.file):
                files = glob.glob(f"{args.file}/*.pdf")
            
            for f in files:
                chunks = process_file(f) # Returns list of dicts with 'text', 'metadata', 'id'
                if not chunks:
                    logger.warning("Skipping %s (no chunks)", f)
                    continue
                    
                logger.info("Split %s into %d chunks.", os.path.basename(f), len(chunks))
                
                # 1. Save full content to Parquet
                # Better approach: flatten metadata into columns for easier debugging/inspection
                flat_chunks = []
                for c in chunks:
                    row = {
                        "id": c["id"],
                        "text": c["text"],
                        "source": c["metadata"].get("source", ""),
                        "section": c["metadata"].get("section", ""),
                        "metadata": c["metadata"] # Keep full dict just in case
                    }
                    flat_chunks.append(row)
                
                df = pd.DataFrame(flat_chunks)
                parquet_path = os.path.join(PARQUET_DIR, f"{os.path.basename(f)}.parquet")
                df.to_parquet(parquet_path, index=False)
                logger.info("Saved full text to %s", parquet_path)

                # 2. Index in Vector DB
                # Parquet is the "Golden Source" for text; Chroma also stores text for fallback.
                # Hydration logic in query prefers Parquet text when available.
                texts_for_embedding = [c["text"] for c in chunks]
                metadatas = [c["metadata"] for c in chunks]
                ids = [c["id"] for c in chunks]
                
                vector_store.add_documents(texts_for_embedding, metadatas, ids)
                logger.info("Indexed %s", f)
                
        except Exception as e:
            logger.error("Ingestion failed: %s", e)

    elif args.command == "query":
        if not args.query:
            logger.error("Please provide a query with --query")
            return
            
        logger.info("--- Querying: '%s' ---", args.query)
        try:
            start_time = time.time()
            
            # 2. Retrieve (IDs + Metadata)
            t0 = time.time()
            initial_results = vector_store.search(args.query, k=50)
            t1 = time.time()
            logger.info("Retrieved %d documents from Vector DB in %.2fs.", len(initial_results), t1 - t0)
            
            # 3. Hydrate from Parquet (Sophisticated Logic)
            # Group by source to optimize file reads
            ids_by_source = {}
            result_map = {r['id']: r for r in initial_results}
            
            for r in initial_results:
                src = r.get("metadata", {}).get("source")
                if src:
                    if src not in ids_by_source:
                        ids_by_source[src] = []
                    ids_by_source[src].append(r['id'])
            
            logger.info("Hydrating text from Parquet...")
            t2 = time.time()
            for src, chunk_ids in ids_by_source.items():
                pq_path = os.path.join(PARQUET_DIR, f"{src}.parquet")
                if os.path.exists(pq_path):
                    try:
                        # §3.2: Column pruning + row filter for efficient reads
                        df = pd.read_parquet(pq_path, columns=["id", "text"])
                        subset = df[df['id'].isin(chunk_ids)]
                        for _, row in subset.iterrows():
                            if row['id'] in result_map:
                                result_map[row['id']]['text'] = row['text']
                    except Exception as e:
                        logger.warning("Failed to read %s: %s", pq_path, e)
                else:
                    logger.warning("Parquet not found for %s, using Vector DB text fallback.", src)
            t3 = time.time()
            logger.info("Hydration complete in %.2fs.", t3 - t2)

            # 4. Rerank
            # Restore legacy top_k=25 for better coverage across multiple documents.
            t4 = time.time()
            reranked_results = reranker.rerank(args.query, initial_results, top_k=25)
            t5 = time.time()
            logger.info("Top %d after reranking in %.2fs.", len(reranked_results), t5 - t4)
            
            seen_sources = set()
            for r in reranked_results:
                src = r.get("metadata", {}).get("source", "unknown")
                if src not in seen_sources:
                    logger.info("Source: %s", src)
                    seen_sources.add(src)

            # 5. Generate
            # Construct context with explicit Source IDs so the LLM can attribute correctly
            context_pieces = []
            total_context_chars = 0
            for r in reranked_results:
                src = r.get("metadata", {}).get("source", "Unknown Source")
                text = r.get("text", "")
                context_pieces.append(f"Source: {src}\nContent:\n{text}")
                total_context_chars += len(text)
            
            context = "\n\n---\n\n".join(context_pieces)
            logger.info("Context Size: %d chars (~%d tokens)", total_context_chars, total_context_chars // 4)

            # DEBUG: Log unique sections found in context
            unique_sections = set()
            for r in reranked_results:
                sec = r.get("metadata", {}).get("section", "Unknown")
                unique_sections.add(f"{r.get('metadata', {}).get('source')} -> {sec}")
            logger.debug("Sections in Context: %s", unique_sections)
            
            # §1.5: User input separated from system instructions via system_prompt parameter
            user_prompt = (
                f"Context from multiple documents:\n{context}\n\n"
                f"Question: {args.query}\n\n"
                "Answer:"
            )
            
            logger.info("Generating answer...")
            t6 = time.time()
            response = llm.generate(user_prompt, system_prompt=SYSTEM_PROMPT)
            t7 = time.time()
            logger.info("Response generated in %.2fs. Total: %.2fs.", t7 - t6, t7 - start_time)
            print("\nAnswer:")
            print(response)
            
        except LLMError as e:
            logger.error("LLM generation failed: %s", e)
        except Exception as e:
            logger.error("Query failed: %s", e)

if __name__ == "__main__":
    main()
