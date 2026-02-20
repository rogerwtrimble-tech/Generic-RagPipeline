from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

class LLMClient(ABC):
    """Abstract Base Class for LLM Providers."""
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: The user prompt.
            system_prompt: Optional system instruction.
            **kwargs: Provider-specific overrides (e.g. temperature).
            
        Returns:
            The generated text string.
        """
        pass
