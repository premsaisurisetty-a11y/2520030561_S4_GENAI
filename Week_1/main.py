import os
import time
import random
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError

# Step 1: Load API key from .env
load_dotenv()

# Step 2: Read Gemini API key
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY was not found! Check your .env file.")

# Step 3: Initialize Gemini client with v1beta endpoint
# v1beta is the primary endpoint supporting Gemini 3 and 2 models
client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})

# Step 4: Make first LLM call with exponential backoff for 503 capacity spikes
prompt = "What is Artificial Intelligence? Explain in simple words."
models_to_try = ["gemini-3.8-flash", "gemini-2.0-flash"]

response = None
for model_name in models_to_try:
    print(f"Connecting to Gemini model: {model_name}...")
    for attempt in range(1, 6):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            if response and response.text:
                break
        except ServerError as e:
            if "503" in str(e) and attempt < 5:
                delay = (2 ** attempt) + random.uniform(0.5, 1.5)
                print(f"  Google servers temporarily busy (503). Retrying in {delay:.1f}s (attempt {attempt}/5)...")
                time.sleep(delay)
            else:
                print(f"  Model {model_name} returned error: {e}")
                break
        except Exception as e:
            if "503" in str(e) and attempt < 5:
                delay = (2 ** attempt) + random.uniform(0.5, 1.5)
                print(f"  Google servers temporarily busy (503). Retrying in {delay:.1f}s (attempt {attempt}/5)...")
                time.sleep(delay)
            else:
                print(f"  Model {model_name} returned error: {e}")
                break
    if response and response.text:
        break

if not response or not response.text:
    raise RuntimeError("Could not retrieve a response from Gemini due to high server demand. Please try again in a few moments.")

# Step 5: Display response
print("\nLLM Response:")
print(response.text)
