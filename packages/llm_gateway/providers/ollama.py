import requests
from typing import Optional
from ..core import LLMClient

class OllamaClient(LLMClient):
    def __init__(self, config: dict):
        self.base_url = config.get("base_url", "http://localhost:11434")
        self.model = config.get("model")
        if not self.model:
            raise ValueError("Ollama model not specified in configuration. Please check your config.yaml and .env file.")
        self.options = config.get("options", {})
        
        # Ensure 'stream' is always false for this synchronous client
        self.options["stream"] = False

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
            response = requests.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
        except Exception as e:
            # simple error handling for now
            return f"Error calling Ollama: {str(e)}"
