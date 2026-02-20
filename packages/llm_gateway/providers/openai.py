import os
from typing import Optional
from ..core import LLMClient, LLMError

class OpenAIClient(LLMClient):
    def __init__(self, config: dict):
        api_key = config.get("api_key")
        # Handle env var interpolation if passed as string "${VAR}"
        if api_key and api_key.startswith("${") and api_key.endswith("}"):
            var_name = api_key[2:-1]
            api_key = os.getenv(var_name)
            
        self.api_key = api_key
        self.model = config.get("model", "gpt-4o")
        self.options = config.get("options", {})
        
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai package not installed. Run `pip install openai`")

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Merge options
        opts = {**self.options, **kwargs}
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                **opts
            )
            return response.choices[0].message.content
        except Exception as e:
            raise LLMError(f"OpenAI call failed: {e}") from e
