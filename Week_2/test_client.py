import unittest
from llm_client import LLMClient, LLMProvider


class FakeProvider(LLMProvider):
    """A fake provider for testing that returns a predictable response without calling any external API."""

    def __init__(self, canned_response: str = "This is a fake response."):
        self.canned_response = canned_response

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        return f"{self.canned_response} (Prompt was: '{prompt}')"


class TestLLMClientWithFakeProvider(unittest.TestCase):
    """Tests the common LLMClient using FakeProvider without Gemini or Ollama."""

    def test_client_returns_response(self):
        fake_provider = FakeProvider(canned_response="Mocked LLM Output")
        client = LLMClient(provider=fake_provider)

        test_prompt = "What is Artificial Intelligence?"
        response = client.generate(test_prompt)

        self.assertIn("Mocked LLM Output", response)
        self.assertIn(test_prompt, response)

    def test_client_handles_different_prompts(self):
        fake_provider = FakeProvider()
        client = LLMClient(provider=fake_provider)

        prompts = ["Hello", "Explain machine learning", "Tell a joke"]
        for p in prompts:
            response = client.generate(p)
            self.assertTrue(len(response) > 0)
            self.assertIn(p, response)

    def test_empty_prompt_raises_error(self):
        fake_provider = FakeProvider()
        client = LLMClient(provider=fake_provider)

        with self.assertRaises(ValueError):
            client.generate("")
        with self.assertRaises(ValueError):
            client.generate("   ")


# Standalone function for pytest discovery
def test_pytest_client_with_fake_provider():
    fake = FakeProvider(canned_response="Pytest Verified")
    client = LLMClient(provider=fake)
    assert "Pytest Verified" in client.generate("Test prompt")


if __name__ == "__main__":
    unittest.main()
