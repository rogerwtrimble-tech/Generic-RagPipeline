import os
from typing import List, Dict, Any
from ..core import Reranker

class FlashRankReranker(Reranker):
    def __init__(self, config: dict):
        self.model_name = config.get("model_name", "ms-marco-MiniLM-L-12-v2")
        self.cache_dir = config.get("cache_dir", "./data/cache/flashrank")
        self.offline_mode = str(config.get("offline_mode", "false")).lower() in ("true", "1", "yes")
        
        os.makedirs(self.cache_dir, exist_ok=True)
        
        try:
            from flashrank import Ranker, RerankRequest
            self.ranker = Ranker(model_name=self.model_name, cache_dir=self.cache_dir)
            self.RerankRequest = RerankRequest
        except ImportError:
            raise ImportError("flashrank package not installed. Run `pip install flashrank`")

    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 10) -> List[Dict[str, Any]]:
        if not documents:
            return []
            
        passages = []
        for doc in documents:
            text = doc.get("text") or doc.get("page_content") or ""
            passages.append({
                "id": doc.get("id", "0"),
                "text": text,
                "meta": doc
            })
            
        rerank_request = self.RerankRequest(query=query, passages=passages)
        
        results = self.ranker.rerank(rerank_request)
        
        # Map back to original format, sorted by score
        # Flashrank returns list of dicts with score
        sorted_docs = []
        for res in results[:top_k]:
            original_doc = res.get("meta", {})
            original_doc["score"] = res.get("score")
            sorted_docs.append(original_doc)
            
        return sorted_docs
