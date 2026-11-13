import os
from dotenv import load_dotenv
from llm_client import LLMClient
from cost_calculator import calculate_cost
from mongo_logger import MongoLogger

load_dotenv()


def main():
    print("=" * 60)
    print("   Week 3: LLM Observability, Cost Calculation & Logging")
    print("=" * 60)

    # 1. Select Provider
    print("Available providers: 'gemini' or 'ollama'")
    choice = input("Enter provider (gemini / ollama) [default: ollama]: ").strip().lower()
    if not choice:
        choice = "ollama"

    try:
        client = LLMClient(provider=choice)
        print(f"[Init] LLMClient ready (Provider: {client.provider_name}, Model: {client.model})")
    except Exception as e:
        print(f"[Error] Failed to initialize LLMClient: {e}")
        return

    # 2. Initialize Mongo Logger
    logger = MongoLogger()

    # 3. Get Prompt
    default_prompt = "Explain how Artificial Intelligence helps in software engineering."
    user_input = input(f"\nEnter prompt (or press Enter for default: '{default_prompt}'): ").strip()
    prompt = user_input if user_input else default_prompt

    print(f"\nSending prompt to {client.provider_name} ({client.model})...")

    # 4. Generate response and get token metrics
    try:
        result = client.generate(prompt)
    except Exception as e:
        print(f"\n[Error] Generation failed: {e}")
        return

    response_text = result["text"]
    prompt_tokens = result["prompt_tokens"]
    completion_tokens = result["completion_tokens"]

    # 5. Calculate cost based on tokens
    cost_data = calculate_cost(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model=client.model,
    )

    # 6. Log interaction to MongoDB
    logged_entry = logger.log(
        prompt=prompt,
        response_text=response_text,
        cost_data=cost_data,
        provider=client.provider_name,
    )

    # 7. Display Results
    print("\n" + "=" * 60)
    print("LLM Response:")
    print("=" * 60)
    print(response_text)

    print("\n" + "=" * 60)
    print("Observability & Metrics Summary:")
    print("=" * 60)
    print(f"Provider Used     : {client.provider_name}")
    print(f"Model Used        : {cost_data['model']}")
    print(f"Prompt Tokens     : {cost_data['prompt_tokens']}")
    print(f"Completion Tokens : {cost_data['completion_tokens']}")
    print(f"Total Tokens      : {cost_data['total_tokens']}")
    print("-" * 60)
    print(f"Input Cost (USD)  : ${cost_data['input_cost_usd']:.8f}")
    print(f"Output Cost (USD) : ${cost_data['output_cost_usd']:.8f}")
    print(f"Total Cost (USD)  : ${cost_data['total_cost_usd']:.8f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
