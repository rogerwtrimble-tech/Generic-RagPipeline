import os
from sentence_transformers import SentenceTransformer, models

class HFEmbeddingsWrapper:
    """Wrapper for sentence-transformers embeddings using all-MiniLM-L6-v2 (Standard, no external deps)"""
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        return [self.model.encode(t).tolist() for t in texts]
    
    def embed_query(self, text):
        return self.model.encode(text).tolist()

# Singleton instance to be used across the application
embeddings = HFEmbeddingsWrapper()
