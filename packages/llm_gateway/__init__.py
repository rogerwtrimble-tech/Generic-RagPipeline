import os
from .core import LLMClient, LLMError
from .providers.ollama import OllamaClient
from .providers.openai import OpenAIClient
from .providers.gemini import GeminiClient
from ..config_utils import load_config

__all__ = ["get_llm", "LLMClient", "LLMError"]

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "config.yaml")

def get_llm(config_path: str = None) -> LLMClient:
    """
    Factory function to get an LLM Client.
    
    Args:
        config_path: Path to a custom config file. If None, uses internal config.yaml
    """
    config = load_config(config_path or _DEFAULT_CONFIG)
    
    # Check for 'active_provider' which simplifies selection
    active_provider = config.get("active_provider")
    
    # Fallback: check legacy 'active: 1' inside keys
    if not active_provider:
        for key, value in config.items():
            if isinstance(value, dict) and value.get("active") == 1:
                active_provider = key
                break
    
    if not active_provider:
        raise ValueError("No active LLM provider found in config.")
        
    provider_config = config.get(active_provider, {})
    
    if active_provider == "ollama":
        return OllamaClient(provider_config)
    elif active_provider == "openai":
        return OpenAIClient(provider_config)
    elif active_provider == "gemini":
        return GeminiClient(provider_config)
    else:
        raise ValueError(f"Unknown LLM provider: {active_provider}")
