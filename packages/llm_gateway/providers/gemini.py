import os
from typing import Optional
from ..core import LLMClient, LLMError

class GeminiClient(LLMClient):
    def __init__(self, config: dict):
        api_key = config.get("api_key")
        
        # Manually handle ${VAR} if likely passed from config loader that missed it 
        # (though our new loader handles it, good to be safe or just trust the loader)
        # The new loader handles it, so we can likely trust config['api_key'] is the value.
        # But looking at previous code, it had manual parsing. 
        # Since we updated __init__.py to handle regex defaults, config['api_key'] should be resolved.
        
        self.api_key = api_key
        self.model_name = config.get("model", "gemini-1.5-pro")
        self.options = config.get("options", {})
        
        try:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)
        except ImportError:
            raise ImportError("google-genai package not installed. Run `pip install google-genai`")

    def generate(self, prompt: str, system_prompt: Optional[str] = None, **kwargs) -> str:
        # Construct the configuration for the generation
        # The new SDK uses 'config' parameter in generate_content
        
        generate_config = {}
        if system_prompt:
            generate_config['system_instruction'] = system_prompt
            
        # Merge other options if needed, e.g. temperature
        if self.options:
            # Map legacy options if necessary, or pass through if they match new SDK
            # For now, let's assume basic usage
            pass

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=generate_config
            )
            return response.text
        except Exception as e:
            raise LLMError(f"Gemini call failed: {e}") from e
