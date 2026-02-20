import os

from sentence_transformers import SentenceTransformer
import torch

class HFEmbeddingsWrapper:
    """Wrapper for sentence-transformers embeddings"""
    def __init__(self, model_name=None):
        if model_name is None:
            model_name = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        
        # Detect optimal hardware device
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
            
        print(f"[INFO] Initializing embedding model on device: {device}")
        
        # Check if offline mode is requested via env vars
        is_offline = os.getenv("HF_HUB_OFFLINE") == "1" or os.getenv("TRANSFORMERS_OFFLINE") == "1"
        
        # Explicitly tell SentenceTransformer to use local files only if offline
        # This is often more reliable than just the env var for some versions
        self.model = SentenceTransformer(model_name, device=device, local_files_only=is_offline)
    
    def embed_documents(self, texts):
        return [self.model.encode(t).tolist() for t in texts]
    
    def embed_query(self, text):
        return self.model.encode(text).tolist()

# Singleton instance to be used across the application
embeddings = HFEmbeddingsWrapper()
