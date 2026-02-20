import os
from typing import List
from ..core import EmbeddingModel

class OpenAIEmbedding(EmbeddingModel):
    def __init__(self, config: dict):
        api_key = config.get("api_key")
        if api_key and api_key.startswith("${") and api_key.endswith("}"):
            var_name = api_key[2:-1]
            api_key = os.getenv(var_name)
            
        self.api_key = api_key
        self.model_name = config.get("model", "text-embedding-3-small")
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai package not installed. Run `pip install openai`")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # OpenAI supports batch embedding
        # Ensure texts are not empty to avoid API errors
        valid_texts = [t.replace("\n", " ") for t in texts if t.strip()] 
        if not valid_texts:
            return []
            
        response = self.client.embeddings.create(
            input=valid_texts,
            model=self.model_name
        )
        return [data.embedding for data in response.data]

    def embed_query(self, text: str) -> List[float]:
        text = text.replace("\n", " ")
        response = self.client.embeddings.create(
            input=[text],
            model=self.model_name
        )
        return response.data[0].embedding
