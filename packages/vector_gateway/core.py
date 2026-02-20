from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class VectorStore(ABC):
    """Abstract Base Class for Vector Stores."""
    
    def __init__(self, config: dict, embedding_model=None):
        self.config = config
        self.embedding_model = embedding_model

    def set_embedder(self, embedding_model):
        """Inject embedding model if not provided at init."""
        self.embedding_model = embedding_model

    @abstractmethod
    def add_documents(self, documents: List[str], metadatas: List[Dict], ids: List[str]) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of text content.
            metadatas: List of metadata dicts.
            ids: List of unique IDs.
        """
        pass
        
    @abstractmethod
    def search(self, query_text: str, k: int = 10, filters: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents.
        
        Args:
            query_text: The query string (will be embedded).
            k: Number of results.
            filters: Optional filters (e.g. {'source': 'file.pdf'}).
            
        Returns:
            List of results, typically [{'id':..., 'text':..., 'metadata':..., 'score':...}]
        """
        pass
