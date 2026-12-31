from pathlib import Path

# A prompt registry stores reusable prompt files and versions.
PROMPT_FOLDER = Path(__file__).parent / "Week-19" / "prompts"

def load_prompt(filename):
    """Read one prompt file from the prompts folder."""
    path = PROMPT_FOLDER / filename
    return path.read_text(encoding="utf-8")

def main():
    system_prompt = load_prompt("system_v2.txt")
    user_template = load_prompt("user_v2.txt")

    question = "What is the last date to pay the examination fee?"
    user_prompt = user_template.format(question=question)

    print("WEEK 19: PROMPT REGISTRY")
    print("\n--- SYSTEM PROMPT (system_v2.txt) ---")
    print(system_prompt)
    print("--- USER PROMPT (user_v2.txt) ---")
    print(user_prompt)

    print("\nWhy keep them separate?")
    print("1. System prompt contains the assistant's role and rules.")
    print("2. User prompt contains the student's current question.")
    print("3. Versioned files make prompt changes easy to track and compare.")

if __name__ == "__main__":
    main()
