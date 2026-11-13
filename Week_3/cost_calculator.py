"""Cost calculator module for computing token-based LLM usage costs."""

# Pricing rates per token (and per 1,000,000 tokens) in USD
PRICING = {
    # Gemini models
    "gemini-3.8-flash": {
        "input_cost_per_token": 0.075 / 1_000_000,
        "output_cost_per_token": 0.30 / 1_000_000,
        "input": 0.075 / 1_000_000,
        "output": 0.30 / 1_000_000,
        "input_per_million": 0.075,
        "output_per_million": 0.30,
    },
    "gemini-3-flash-pro": {
        "input_cost_per_token": 0.15 / 1_000_000,
        "output_cost_per_token": 0.60 / 1_000_000,
        "input": 0.15 / 1_000_000,
        "output": 0.60 / 1_000_000,
        "input_per_million": 0.15,
        "output_per_million": 0.60,
    },
    "gemini-2.0-flash": {
        "input_cost_per_token": 0.075 / 1_000_000,
        "output_cost_per_token": 0.30 / 1_000_000,
        "input": 0.075 / 1_000_000,
        "output": 0.30 / 1_000_000,
        "input_per_million": 0.075,
        "output_per_million": 0.30,
    },
    "gemini-1.5-flash": {
        "input_cost_per_token": 0.075 / 1_000_000,
        "output_cost_per_token": 0.30 / 1_000_000,
        "input": 0.075 / 1_000_000,
        "output": 0.30 / 1_000_000,
        "input_per_million": 0.075,
        "output_per_million": 0.30,
    },
    # Ollama models (Local inference is $0.00 / token)
    "llama3.2": {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "input": 0.0,
        "output": 0.0,
        "input_per_million": 0.0,
        "output_per_million": 0.0,
    },
    "ollama": {
        "input_cost_per_token": 0.0,
        "output_cost_per_token": 0.0,
        "input": 0.0,
        "output": 0.0,
        "input_per_million": 0.0,
        "output_per_million": 0.0,
    },
    "default": {
        "input_cost_per_token": 0.10 / 1_000_000,
        "output_cost_per_token": 0.30 / 1_000_000,
        "input": 0.10 / 1_000_000,
        "output": 0.30 / 1_000_000,
        "input_per_million": 0.10,
        "output_per_million": 0.30,
    },
}

# Alias for backwards compatibility
MODEL_RATES = PRICING


def calculate_cost(prompt_tokens: int, completion_tokens: int, model: str = "gemini-3.8-flash") -> dict:
    """Calculate the cost of an LLM call based on token counts and model pricing.

    Args:
        prompt_tokens: Number of input/prompt tokens.
        completion_tokens: Number of output/completion tokens.
        model: The model identifier used for pricing lookups.

    Returns:
        dict: A dictionary containing tokens and cost breakdown in USD.
    """
    model_key = model.lower().strip()
    pricing_entry = PRICING.get(model_key, PRICING["default"])

    input_rate = pricing_entry["input_cost_per_token"]
    output_rate = pricing_entry["output_cost_per_token"]

    input_cost = prompt_tokens * input_rate
    output_cost = completion_tokens * output_rate
    total_cost = input_cost + output_cost
    total_tokens = prompt_tokens + completion_tokens

    return {
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "input_cost_usd": round(input_cost, 8),
        "output_cost_usd": round(output_cost, 8),
        "total_cost_usd": round(total_cost, 8),
        "pricing": pricing_entry,
    }
