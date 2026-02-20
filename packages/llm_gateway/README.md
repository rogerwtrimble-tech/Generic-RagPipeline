# LLM Gateway Package

This package provides a unified interface for interacting with various Large Language Models (LLMs) like OpenAI, Google Gemini, and local Ollama models.

## Usage

### 1. Installation
Ensure your project has the required dependencies:
- `langchain-community`
- `langchain-openai`
- `langchain-google-genai`
- `ollama`
- `pyyaml`

### 2. Configuration (Runtime)

You do **not** need to edit any code inside this package. Configuration is handled entirely via **Environment Variables**.

Set the following variables in your system environment or a `.env` file:

| Variable | Description | Options |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | **REQUIRED**. Selects which provider to use. | `ollama`, `gemini`, `openai` |
| `GOOGLE_API_KEY` | Required if using `gemini`. | Your Google AI Studio Key |
| `OPENAI_API_KEY` | Required if using `openai`. | Your OpenAI API Key |
| `OLLAMA_URL` | Optional. URL for Ollama instance. | Default: `http://localhost:11434` |

### 3. Example Code

```python
from packages.llm_gateway import get_llm

# The gateway automatically reads LLM_PROVIDER from the environment
try:
    llm = get_llm()
    response = llm.generate("Hello, world!")
    print(response)
except ValueError as e:
    print(f"Configuration Error: {e}")
```

### 4. Adding New Providers
To add a new provider, you would edit `config.yaml` to add a new section and `__init__.py` to instantiate the new client class. 
