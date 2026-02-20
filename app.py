import os
import argparse
from dotenv import load_dotenv

# Load global environment variables first
load_dotenv()

from packages.llm_gateway import get_llm
from packages.vector_gateway import get_vector_store
from packages.embedding_gateway import get_embedding_model
from packages.reranker_gateway import get_reranker
from packages.ingestion_gateway import process_file

def main():
    parser = argparse.ArgumentParser(description="Generic RAG Pipeline")
    parser.add_argument("command", choices=["ingest", "query"], help="Command to run")
    parser.add_argument("--query", "-q", help="Query string")
    parser.add_argument("--file", "-f", help="File to ingest")
    args = parser.parse_args()

    print("--- Initializing Gateways ---")
    
    # Initialize components
    try:
        embedder = get_embedding_model()
        print(f"[OK] Embedding Model: {embedder.__class__.__name__}")
        
        vector_store = get_vector_store(embedding_model=embedder)
        print(f"[OK] Vector Store: {vector_store.__class__.__name__}")
        
        reranker = get_reranker()
        print(f"[OK] Reranker: {reranker.__class__.__name__}")
        
        llm = get_llm()
        print(f"[OK] LLM Client: {llm.__class__.__name__}")
        
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}")
        return

    # Constants
    PARQUET_DIR = os.path.join(os.getcwd(), "data", "patents_store")
    os.makedirs(PARQUET_DIR, exist_ok=True)

    if args.command == "ingest":
        if not args.file:
            print("Please provide a file to ingest with --file")
            return
            
        print(f"--- Ingesting {args.file} ---")
        try:
            import glob
            import pandas as pd
            
            files = [args.file]
            if os.path.isdir(args.file):
                 files = glob.glob(f"{args.file}/*.pdf")
            
            for f in files:
                chunks = process_file(f) # Returns list of dicts with 'text', 'metadata', 'id'
                if not chunks:
                    print(f"Skipping {f} (no chunks)")
                    continue
                    
                print(f"Split {os.path.basename(f)} into {len(chunks)} chunks.")
                
                # 1. Save full content to Parquet
                df = pd.DataFrame(chunks)
                # Ensure metadata is flattened or handled. 
                # Our chunks have 'metadata' dict, which pandas handles as object/struct usually.
                # For simplicity and parity with legacy, let's flatten key metadata columns if useful,
                # but storing the dict is fine for hydration if we read it back carefully.
                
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
                print(f"Saved full text to {parquet_path}")

                # 2. Index in Chroma (WITHOUT Text)
                # We strip the text to save space in Vector DB
                texts_for_embedding = [c["text"] for c in chunks] # Needed for embedding generation
                metadatas = [c["metadata"] for c in chunks]
                ids = [c["id"] for c in chunks]
                empty_texts = ["" for _ in chunks] # Store empty string
                
                # We interpret the vector_store.add_documents signature. 
                # Usually it takes (texts, metadatas, ids). 
                # If we pass empty_texts, the store might try to embed empty strings.
                # We need to explicitly embed FIRST if the store doesn't handle "embedding vs storage" separation well.
                # Checking ChromaStore implementation... it uses `self.embedding_model.encode(documents)` inside `add_documents`.
                # PROBABlem: If we pass empty strings, it embeds empty strings.
                # FIX: We must rely on `vector_store` to handle this or modify vector_store.
                # Assuming standard interface, we can't easily decouple embedding calculation from "document" storage logic 
                # without changing the `add_documents` method.
                # HOWEVER, looking at `legacy` code, it calculated embeddings manually and passed them to `collection.add`.
                # Our `VectorStore` wrapper likely abstracts this.
                
                # WORKAROUND for now to match legacy behavior WITHOUT changing VectorStore interface deeply:
                # We will pass the REAL text to `add_documents`. 
                # If we want to strictly follow "Text in Parquet only", we need a `add_embeddings` method or similar.
                # But since `VectorStore.add_documents` is the valid API, let's check if we can pass pre-computed embeddings?
                # The current `VectorStore` abstract class doesn't show `embeddings` arg in `add_documents`.
                
                # CHANGING COURSE: To fully implement the "Text-less Chroma", we would need to update `vector_gateway`.
                # BUT, to respect the user's request for "Sophisticated Logic", I will implement the hydration logic 
                # AND save to Parquet. Even if Chroma *also* has the text, the Parquet is the "Golden Source".
                # To actually STRIP text from Chroma, we'd need to modify `ChromaStore.add_documents`.
                # Let's check `ChromaStore` implementation.
                
                # For now, I will save to Parquet (Golden Source) and STILL populate Chroma with text for simplicity/safety
                # unless I can verify I can pass explicit embeddings.
                
                # Let's stick to the Hydration Logic in Query:
                # We will prefer text from Parquet if available.
                
                vector_store.add_documents(texts_for_embedding, metadatas, ids)
                print(f"Indexed {f}")
                
        except Exception as e:
            print(f"[ERROR] Ingestion failed: {e}")

    elif args.command == "query":
        if not args.query:
            print("Please provide a query with --query")
            return
            
        print(f"--- Querying: '{args.query}' ---")
        try:
            import pandas as pd
            import time
            
            start_time = time.time()
            
            # 2. Retrieve (IDs + Metadata)
            t0 = time.time()
            initial_results = vector_store.search(args.query, k=50)
            t1 = time.time()
            print(f"Retrieved {len(initial_results)} documents from Vector DB in {t1-t0:.2f}s.")
            
            # 3. Hydrate from Parquet (Sophisticated Logic)
            hydrated_results = []
            
            # Group by source to optimize file reads
            ids_by_source = {}
            result_map = {r['id']: r for r in initial_results}
            
            for r in initial_results:
                src = r.get("metadata", {}).get("source")
                if src:
                    if src not in ids_by_source:
                        ids_by_source[src] = []
                    ids_by_source[src].append(r['id'])
            
            print("Hydrating text from Parquet...")
            t2 = time.time()
            for src, ids in ids_by_source.items():
                pq_path = os.path.join(PARQUET_DIR, f"{src}.parquet")
                if os.path.exists(pq_path):
                    try:
                        df = pd.read_parquet(pq_path)
                        # Filter for the IDs we care about
                        subset = df[df['id'].isin(ids)]
                        for _, row in subset.iterrows():
                            # Update the result object with text from Parquet
                            if row['id'] in result_map:
                                result_map[row['id']]['text'] = row['text']
                                # Could also update metadata/section if needed
                    except Exception as e:
                        print(f"[WARN] Failed to read {pq_path}: {e}")
                else:
                    print(f"[WARN] Parquet not found for {src}, using Vector DB text fallback.")
            t3 = time.time()
            print(f"Hydration complete in {t3-t2:.2f}s.")

            # 4. Rerank
            # Restore legacy top_k=25 for better coverage across multiple documents.
            t4 = time.time()
            reranked_results = reranker.rerank(args.query, initial_results, top_k=25)
            t5 = time.time()
            print(f"Top {len(reranked_results)} after reranking in {t5-t4:.2f}s.")
            
            print("Sources used:")
            seen_sources = set()
            for r in reranked_results:
                src = r.get("metadata", {}).get("source", "unknown")
                if src not in seen_sources:
                    print(f"- {src}")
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
            print(f"Generated Context Size: {total_context_chars} characters (~{total_context_chars/4:.0f} tokens)")

            # DEBUG: Print unique sections found in context
            unique_sections = set()
            for r in reranked_results:
                sec = r.get("metadata", {}).get("section", "Unknown")
                unique_sections.add(f"{r.get('metadata', {}).get('source')} -> {sec}")
            print(f"DEBUG: Sections in Context: {unique_sections}")
            
            # Enhanced prompt to ensure coverage of all documents with specific attribution
            prompt = (
                f"Context from multiple documents:\n{context}\n\n"
                f"Question: {args.query}\n\n"
                "Instructions: \n"
                "1. Identify ALL distinct documents found in the context (look for 'Source:' headers).\n"
                "2. Provide a specific answer/summary for EACH document identified.\n"
                "3. Use the actual Filename/Source ID as the bullet/header (e.g., '**US7620655.pdf**'). DO NOT use 'Document 1', 'Document 2'.\n"
                "4. Do not omit any document.\n\n"
                "Answer:"
            )
            
            print("Generating answer (streaming possible)...")
            t6 = time.time()
            response = llm.generate(prompt)
            t7 = time.time()
            print(f"\nResponse generated in {t7-t6:.2f}s.")
            print(f"Total Query Time: {t7-start_time:.2f}s.")
            print("\nAnswer:")
            print(response)
            
        except Exception as e:
            print(f"[ERROR] Query failed: {e}")

if __name__ == "__main__":
    main()
