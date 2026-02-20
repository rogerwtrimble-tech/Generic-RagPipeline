import os
from .core import EmbeddingModel
from .providers.huggingface import HuggingFaceEmbedding
from .providers.openai import OpenAIEmbedding
from ..config_utils import load_config

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "config.yaml")

def get_embedding_model(config_path: str = None) -> EmbeddingModel:
    config = load_config(config_path or _DEFAULT_CONFIG)
    
    active_provider = config.get("active_provider")
    if not active_provider:
        # Fallback to internal active: 1 check
        for key, value in config.items():
            if isinstance(value, dict) and value.get("active") == 1:
                active_provider = key
                break
                
    if not active_provider:
        raise ValueError("No active Embedding provider found.")
        
    provider_config = config.get(active_provider, {})
    
    if active_provider == "huggingface":
        return HuggingFaceEmbedding(provider_config)
    elif active_provider == "openai":
        return OpenAIEmbedding(provider_config)
    else:
        raise ValueError(f"Unknown Embedding provider: {active_provider}")
