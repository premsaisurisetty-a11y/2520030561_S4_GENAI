from llm_client import LLMClient, GeminiProvider, OllamaProvider


def main():
    print("=== Multi-Provider LLM Client ===")
    print("Available providers:")
    print("  - gemini : Use Google Gemini API (requires GEMINI_API_KEY in .env)")
    print("  - ollama : Use locally downloaded llama3.2 model (requires local Ollama running)")

    choice = input("\nEnter provider (gemini / ollama): ").strip().lower()

    if choice == "gemini":
        try:
            provider = GeminiProvider()
            print(f"Connected to Gemini (model: {provider.model})")
        except Exception as e:
            print(f"Error initializing Gemini provider: {e}")
            return
    elif choice == "ollama":
        provider = OllamaProvider(model="llama3.2")
        print(f"Configured Ollama provider (model: {provider.model})")
    else:
        print(f"Invalid provider '{choice}'. Please enter 'gemini' or 'ollama'.")
        return

    client = LLMClient(provider=provider)

    prompt = input("\nEnter your prompt: ").strip()
    if not prompt:
        print("Prompt cannot be empty.")
        return

    print(f"\nSending prompt to {choice.title()}...")
    try:
        response = client.generate(prompt)
        print("\nLLM Response:")
        print(response)
    except Exception as e:
        print(f"\nError generating response: {e}")


if __name__ == "__main__":
    main()
