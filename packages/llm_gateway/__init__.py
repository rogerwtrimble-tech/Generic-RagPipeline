import os
import yaml
import re
from .core import LLMClient
from .providers.ollama import OllamaClient
from .providers.openai import OpenAIClient
from .providers.gemini import GeminiClient

def load_config(path: str = None) -> dict:
    if path is None:
        # Default to config.yaml in this package
        path = os.path.join(os.path.dirname(__file__), "config.yaml")
        
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")
        
    with open(path, "r") as f:
        # Load raw YAML
        content = f.read()
        
    # Simple Env Var Interpolation ${VAR} -> Value
    # This is a lightweight substitute to avoid heavy dependencies
    # Regex for ${VAR} or ${VAR:-default}
    pattern = re.compile(r'\$\{(\w+)(?::-([^}]+))?\}')
    
    def replacer(match):
        var_name = match.group(1)
        default_val = match.group(2)
        # return env var if exists, else default, else original string
        return os.getenv(var_name, default_val if default_val is not None else match.group(0))
        
    content_expanded = pattern.sub(replacer, content)
    return yaml.safe_load(content_expanded)

def get_llm(config_path: str = None) -> LLMClient:
    """
    Factory function to get an LLM Client.
    
    Args:
        config_path: Path to a custom config file. If None, uses internal config.yaml
    """
    config = load_config(config_path)
    
    # Check for 'active_provider' which simplifies selection
    active_provider = config.get("active_provider")
    
    # Fallback: check legacy 'active: 1' inside keys
    if not active_provider:
        for key, value in config.items():
            if isinstance(value, dict) and value.get("active") == 1:
                active_provider = key
                break
    
    if not active_provider:
        raise ValueError("No active LLM provider found in config.")
        
    provider_config = config.get(active_provider, {})
    
    if active_provider == "ollama":
        return OllamaClient(provider_config)
    elif active_provider == "openai":
        return OpenAIClient(provider_config)
    elif active_provider == "gemini":
        return GeminiClient(provider_config)
    else:
        raise ValueError(f"Unknown LLM provider: {active_provider}")
