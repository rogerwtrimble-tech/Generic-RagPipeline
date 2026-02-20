import os
import yaml
import re
from .core import Reranker
from .providers.flashrank import FlashRankReranker

# Reusing the simple config loader logic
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

def get_reranker(config_path: str = None) -> Reranker:
    config = load_config(config_path)
    
    active_provider = config.get("active_provider")
    if not active_provider:
        for key, value in config.items():
            if isinstance(value, dict) and value.get("active") == 1:
                active_provider = key
                break
                
    if not active_provider:
        # If explicitly no reranker is desired or found, we could return a NoOp reranker
        # But for now let's raise error or minimal default
        print("[WARN] No active Reranker provider found. Returning NoOp.")
        return NoOpReranker()
        
    provider_config = config.get(active_provider, {})
    
    if active_provider == "flashrank":
        return FlashRankReranker(provider_config)
    elif active_provider == "cohere":
        # Placeholder for cohere
        raise NotImplementedError("Cohere reranker not yet implemented.")
    else:
        raise ValueError(f"Unknown Reranker provider: {active_provider}")

class NoOpReranker(Reranker):
    def rerank(self, query, documents, top_k=10):
        # Just return top k from original
        return documents[:top_k]
