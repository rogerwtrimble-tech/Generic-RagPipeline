import os
from .core import VectorStore
from .providers.chroma import ChromaStore
from .providers.weaviate import WeaviateStore
from ..config_utils import load_config

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "config.yaml")

def get_vector_store(config_path: str = None, embedding_model=None) -> VectorStore:
    config = load_config(config_path or _DEFAULT_CONFIG)
    
    active_provider = config.get("active_provider")
    if not active_provider:
        for key, value in config.items():
            if isinstance(value, dict) and value.get("active") == 1:
                active_provider = key
                break
                
    if not active_provider:
        raise ValueError("No active Vector Store provider found.")
        
    provider_config = config.get(active_provider, {})
    
    if active_provider == "chroma":
        return ChromaStore(provider_config, embedding_model)
    elif active_provider == "weaviate":
        return WeaviateStore(provider_config, embedding_model)
    else:
        raise ValueError(f"Unknown Vector Store provider: {active_provider}")
