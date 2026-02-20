from abc import ABC, abstractmethod
from typing import List, Dict, Any

class FileLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> str:
        """Load text from a file."""
        pass

class ContentProcessor(ABC):
    @abstractmethod
    def process(self, text: str, metadata: Dict) -> List[Dict]:
        """Split text into chunks with metadata."""
        pass
