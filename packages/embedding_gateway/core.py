from abc import ABC, abstractmethod
from typing import List, Union

class EmbeddingModel(ABC):
    """Abstract Base Class for Embedding Models."""
    
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of texts.
        
        Args:
            texts: List of strings to embed.
            
        Returns:
            List of embedding vectors (list of floats).
        """
        pass
        
    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query text.
        
        Args:
            text: Query string.
            
        Returns:
            Embedding vector (list of floats).
        """
        pass
