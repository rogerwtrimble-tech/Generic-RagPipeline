import requests
from typing import Optional
from ..core import LLMClient, LLMError

class OllamaClient(LLMClient):
    def __init__(self, config: dict):
        self.base_url = config.get("base_url", "http://localhost:11434")
        self.model = config.get("model")
        if not self.model:
            raise ValueError("Ollama model not specified in configuration. Please check your config.yaml and .env file.")
        self.options = config.get("options", {})
        
        # Ensure 'stream' is always false for this synchronous client
        self.options["stream"] = False
        
        # Reuse TCP connections across generate() calls
        self.session = requests.Session()

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        url = f"{self.base_url}/api/generate"
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {**self.options, **kwargs}
        }
        
        if system_prompt:
            payload["system"] = system_prompt
            
        try:
            response = self.session.post(url, json=payload, timeout=(10, 300))
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except Exception as e:
            raise LLMError(f"Ollama call failed: {e}") from e
