import os
import logging
import chromadb
from typing import List, Dict, Any, Optional
from ..core import VectorStore

logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 128

class ChromaStore(VectorStore):
    def __init__(self, config: dict, embedding_model=None):
        super().__init__(config, embedding_model)
        
        db_path = config.get("path", "./data/chroma_db")
        collection_name = config.get("collection_name", "rag_collection")
        
        os.makedirs(db_path, exist_ok=True)
        
        # Initialize Client
        # PersistentClient is efficient
        self.client = chromadb.PersistentClient(path=db_path)
        
        # We explicitly set embedding_function=None to prevent Chroma from loading 
        # its default sentence-transformers/all-MiniLM-L6-v2 model.
        # This saves memory and prevents "UNEXPECTED" warnings from double-loading.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None 
        )
    
    def add_documents(self, documents: List[str], metadatas: List[Dict], ids: List[str]) -> None:
        if not documents:
            return
            
        # Batch embedding + insertion to avoid OOM on large corpora
        for start in range(0, len(documents), EMBEDDING_BATCH_SIZE):
            end = min(start + EMBEDDING_BATCH_SIZE, len(documents))
            batch_docs = documents[start:end]
            batch_metas = metadatas[start:end]
            batch_ids = ids[start:end]
            
            embeddings = None
            if self.embedding_model:
                embeddings = self.embedding_model.embed_documents(batch_docs)
                
            self.collection.add(
                documents=batch_docs,
                metadatas=batch_metas,
                ids=batch_ids,
                embeddings=embeddings
            )
            logger.debug("Indexed batch %d-%d of %d", start, end, len(documents))
        
    def search(self, query_text: str, k: int = 10, filters: Optional[Dict] = None) -> List[Dict[str, Any]]:
        
        query_embeddings = None
        if self.embedding_model:
            query_embeddings = [self.embedding_model.embed_query(query_text)]
        else:
            # Fallback or error?
            # If no embedder, we rely on Chroma's default? Risk of mismatch.
            raise ValueError("No embedding model set for VectorStore. Call set_embedder() first.")
            
        results = self.collection.query(
            query_embeddings=query_embeddings,
            n_results=k,
            where=filters
        )
        
        # Normalize results to list of dicts
        # Chroma returns lists of lists
        normalized = []
        if results['ids']:
            ids = results['ids'][0]
            docs = results['documents'][0]
            metas = results['metadatas'][0]
            dists = results['distances'][0] if 'distances' in results else [0]*len(ids)
            
            for i in range(len(ids)):
                normalized.append({
                    "id": ids[i],
                    "text": docs[i],
                    "metadata": metas[i],
                    "score": 1.0 - dists[i] # Convert distance to similarity roughly
                })
                
        return normalized
