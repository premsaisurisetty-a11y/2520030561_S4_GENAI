import os
import random
import time
from abc import ABC, abstractmethod
import requests
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


class LLMProvider(ABC):
    """Abstract base class defining the shared interface for all LLM providers."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Send a prompt and return the generated response string."""
        pass


class GeminiProvider(LLMProvider):
    """Provider for Google Gemini API."""

    def __init__(self, api_key: str = None, model: str = "gemini-3.8-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY was not found! Check your .env file.")

        self.model = model
        from google import genai
        self.client = genai.Client(api_key=self.api_key)

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        last_error = None
        max_attempts = 5

        for attempt in range(1, max_attempts + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                last_error = e
                err_str = str(e)
                if "503" in err_str and attempt < max_attempts:
                    delay = (2 ** attempt) + random.uniform(0.5, 1.5)
                    print(f"Google server reported high demand (503). Retrying in {delay:.1f}s (attempt {attempt}/{max_attempts})...")
                    time.sleep(delay)
                else:
                    if "503" not in err_str:
                        raise e

        raise last_error if last_error else RuntimeError("Failed to generate response from Gemini.")


class OllamaProvider(LLMProvider):
    """Provider for local Ollama server running llama3.2."""

    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
        }

        try:
            response = requests.post(url, json=payload, timeout=60)
            if response.status_code != 200:
                try:
                    err_json = response.json()
                    err_msg = err_json.get("error", response.text)
                except Exception:
                    err_msg = response.text
                if "not found" in err_msg.lower():
                    raise RuntimeError(
                        f"Ollama model '{self.model}' is not downloaded yet!\n"
                        f"-> Fix: Run 'ollama run {self.model}' in a terminal to download it."
                    )
                raise RuntimeError(f"Ollama server error ({response.status_code}): {err_msg}")
            data = response.json()
            return data.get("response", "").strip()
        except requests.exceptions.ConnectionError:
            raise ConnectionError(
                f"Could not connect to Ollama at {self.base_url}. "
                "Ensure Ollama is installed and running, and the model is downloaded "
                f"(run: 'ollama run {self.model}' in a terminal)."
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}")


class LLMClient:
    """Unified LLM Client which uses whichever provider is selected."""

    def __init__(self, provider: LLMProvider):
        if isinstance(provider, str):
            provider_name = provider.lower().strip()
            if provider_name == "gemini":
                self.provider = GeminiProvider()
            elif provider_name == "ollama":
                self.provider = OllamaProvider()
            else:
                raise ValueError(f"Unknown provider '{provider}'. Use 'gemini' or 'ollama'.")
        elif isinstance(provider, LLMProvider):
            self.provider = provider
        else:
            raise TypeError("provider must be an instance of LLMProvider or a string ('gemini', 'ollama').")

    def generate(self, prompt: str) -> str:
        """Send prompt to the selected provider and return response."""
        return self.provider.generate(prompt)
