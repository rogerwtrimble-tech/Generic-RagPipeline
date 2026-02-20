import os
import yaml
import re


def load_config(path: str) -> dict:
    """
    Load a YAML config file with environment variable interpolation.
    
    Supports ${VAR} and ${VAR:-default} syntax.
    
    Args:
        path: Absolute or relative path to the YAML config file.
        
    Returns:
        Parsed config dictionary.
    """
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
