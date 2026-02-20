import logging
from typing import List
from ..core import EmbeddingModel

logger = logging.getLogger(__name__)

class HuggingFaceEmbedding(EmbeddingModel):
    def __init__(self, config: dict):
        self.model_name = config.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
        self.device = config.get("device", "auto")
        self.offline_mode = str(config.get("offline_mode", "false")).lower() in ("true", "1", "yes")
        self.cache_dir = config.get("cache_dir", "./data/cache/embeddings")
        
        try:
            from sentence_transformers import SentenceTransformer
            import torch
            
            # Determine device
            if self.device == "auto":
                if torch.backends.mps.is_available():
                    self.device = "mps"
                elif torch.cuda.is_available():
                    self.device = "cuda"
                else:
                    self.device = "cpu"
                    
            logger.info("Initializing embedding model on device: %s", self.device)
            
            # Initialize model
            # local_files_only=True ensures we don't try to hit HuggingFace Hub if offline
            self.model = SentenceTransformer(
                self.model_name, 
                device=self.device, 
                cache_folder=self.cache_dir,
                local_files_only=self.offline_mode
            )
            
        except ImportError:
            raise ImportError("sentence-transformers package not installed. Run `pip install sentence-transformers`")
            
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts)
        return embeddings.tolist()
        
    def embed_query(self, text: str) -> List[float]:
        embedding = self.model.encode(text)
        return embedding.tolist()
