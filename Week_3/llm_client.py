import os
import random
import time
from abc import ABC, abstractmethod
import requests
from dotenv import load_dotenv

load_dotenv()


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str) -> dict:
        """Send prompt and return dictionary with text and token counts."""
        pass


class GeminiProvider(LLMProvider):
    """Gemini LLM Provider using Google GenAI SDK."""

    def __init__(self, api_key: str = None, model: str = "gemini-3.8-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY was not found! Check your .env file.")

        self.model = model
        from google import genai
        self.client = genai.Client(api_key=self.api_key)

    def generate(self, prompt: str, max_retries: int = 5) -> dict:
        """Send prompt to Gemini and return text along with token usage statistics."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        response = None
        last_error = None

        for attempt in range(1, max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                if response and response.text:
                    break
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str and attempt < max_retries:
                    delay = (2 ** attempt) + random.uniform(0.5, 1.5)
                    print(f"Google server reported high demand (503). Retrying in {delay:.1f}s (attempt {attempt}/{max_retries})...")
                    time.sleep(delay)
                else:
                    raise e

        if not response or not response.text:
            raise last_error if last_error else RuntimeError("Failed to get response from Gemini.")

        # Extract token usage metadata from response
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        if hasattr(response, "usage_metadata") and response.usage_metadata is not None:
            prompt_tokens = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
            completion_tokens = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
            total_tokens = getattr(response.usage_metadata, "total_token_count", 0) or (prompt_tokens + completion_tokens)

        # Fallback estimation if metadata is 0
        if total_tokens == 0:
            prompt_tokens = max(1, len(prompt.split()) * 4 // 3)
            completion_tokens = max(1, len(response.text.split()) * 4 // 3)
            total_tokens = prompt_tokens + completion_tokens

        return {
            "text": response.text.strip(),
            "model": self.model,
            "provider": "gemini",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        }


class OllamaProvider(LLMProvider):
    """Ollama LLM Provider supporting local daemon and remote/cloud endpoints with optional API key."""

    def __init__(self, model: str = None, base_url: str = None, api_key: str = None):
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.api_key = api_key or os.getenv("OLLAMA_API_KEY", "")

    def generate(self, prompt: str) -> dict:
        """Send prompt to Ollama and return text along with token usage statistics."""
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        url = f"{self.base_url}/api/generate"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=120)

            # Check if Ollama returned an error (e.g. model not found)
            if response.status_code != 200:
                try:
                    err_json = response.json()
                    err_msg = err_json.get("error", response.text)
                except Exception:
                    err_msg = response.text

                if "not found" in err_msg.lower():
                    raise RuntimeError(
                        f"Ollama model '{self.model}' is not downloaded yet!\n"
                        f"-> Fix: Run 'ollama run {self.model}' or 'ollama pull {self.model}' in your terminal to download it."
                    )
                raise RuntimeError(f"Ollama server error ({response.status_code}): {err_msg}")

            data = response.json()
            response_text = data.get("response", "").strip()
            prompt_tokens = data.get("prompt_eval_count", 0) or max(1, len(prompt.split()) * 4 // 3)
            completion_tokens = data.get("eval_count", 0) or max(1, len(response_text.split()) * 4 // 3)
            total_tokens = prompt_tokens + completion_tokens

            return {
                "text": response_text,
                "model": self.model,
                "provider": "ollama",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure Ollama is running (run 'ollama serve' in a terminal)."
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}")


class LLMClient:
    """Unified LLM Client that delegates calls to any selected LLMProvider."""

    def __init__(self, provider: LLMProvider = None):
        if provider is None:
            if os.getenv("OLLAMA_API_KEY") or os.getenv("USE_OLLAMA") == "true":
                self.provider = OllamaProvider()
            else:
                self.provider = GeminiProvider()
        elif isinstance(provider, str):
            p_name = provider.lower().strip()
            if p_name == "ollama":
                self.provider = OllamaProvider()
            elif p_name == "gemini":
                self.provider = GeminiProvider()
            else:
                raise ValueError(f"Unknown provider '{provider}'. Use 'gemini' or 'ollama'.")
        elif isinstance(provider, LLMProvider):
            self.provider = provider
        else:
            raise TypeError("provider must be an instance of LLMProvider or a string ('gemini', 'ollama').")

    @property
    def model(self) -> str:
        return getattr(self.provider, "model", "unknown")

    @property
    def provider_name(self) -> str:
        if isinstance(self.provider, OllamaProvider):
            return "ollama"
        elif isinstance(self.provider, GeminiProvider):
            return "gemini"
        return "custom"

    def generate(self, prompt: str) -> dict:
        """Send prompt using configured provider and return response dict."""
        return self.provider.generate(prompt)
