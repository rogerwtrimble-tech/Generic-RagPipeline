import os
import yaml
import re
from .core import EmbeddingModel
from .providers.huggingface import HuggingFaceEmbedding
from .providers.openai import OpenAIEmbedding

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

def get_embedding_model(config_path: str = None) -> EmbeddingModel:
    config = load_config(config_path)
    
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
