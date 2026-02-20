import os
import logging
from .core import Reranker
from .providers.flashrank import FlashRankReranker
from ..config_utils import load_config

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "config.yaml")

def get_reranker(config_path: str = None) -> Reranker:
    config = load_config(config_path or _DEFAULT_CONFIG)
    
    active_provider = config.get("active_provider")
    if not active_provider:
        for key, value in config.items():
            if isinstance(value, dict) and value.get("active") == 1:
                active_provider = key
                break
                
    if not active_provider:
        # If explicitly no reranker is desired or found, we could return a NoOp reranker
        # But for now let's raise error or minimal default
        logger.warning("No active Reranker provider found. Returning NoOp.")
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
