import os
import yaml
import re
from .core import VectorStore
from .providers.chroma import ChromaStore
from .providers.weaviate import WeaviateStore

def load_config(path: str = None) -> dict:
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
        
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
        
    with open(path, "r") as f:
        content = f.read()
        
    # Regex for ${VAR} or ${VAR:-default}
    pattern = re.compile(r'\$\{(\w+)(?::-([^}]+))?\}')
    def replacer(match):
        var_name = match.group(1)
        default_val = match.group(2)
        return os.getenv(var_name, default_val if default_val is not None else match.group(0))
        
    content_expanded = pattern.sub(replacer, content)
    return yaml.safe_load(content_expanded)

def get_vector_store(config_path: str = None, embedding_model=None) -> VectorStore:
    config = load_config(config_path)
    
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
