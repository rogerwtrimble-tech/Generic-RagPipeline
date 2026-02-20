from abc import ABC, abstractmethod
from typing import List, Dict, Any

class Reranker(ABC):
    """Abstract Base Class for Rerankers."""
    
    @abstractmethod
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Rerank a list of documents based on a query.
        
        Args:
            query: The search query.
            documents: List of document dicts. Must contain 'text' or 'content' field.
            top_k: Number of top results to return.
            
        Returns:
            List of reranked document dicts, usually with a 'score' field added.
        """
        pass
