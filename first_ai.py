import os
import time
from google import genai
from google.genai import errors

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    print("API key not found.")
    print('Run this first:')
    print('$env:GEMINI_API_KEY="YOUR_API_KEY"')
    raise SystemExit

client = genai.Client(api_key=api_key)

prompt = """
You are an AI tutor helping a second-year ECE student.

Explain: "What is an embedding in Generative AI?"

Use exactly this format:

Definition:
Write two simple sentences.

Simple analogy:
Give one real-world analogy.

ECE connection:
Give one example related to sensors or signal processing.

Interview answer:
Give a concise answer that can be spoken in 30 seconds.

Do not use complicated mathematics.
"""

models = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

response = None

for model in models:
    for attempt in range(3):
        try:
            print(f"Trying {model}...")

            response = client.models.generate_content(
                model=model,
                contents=prompt
            )

            print("\nAnswer:\n")
            print(response.text)
            raise SystemExit

        except errors.ServerError:
            print(f"{model} is temporarily busy. Retrying...")
            time.sleep(5)

print("\nAll Gemini models are temporarily unavailable.")
print("Your code and API key are working correctly.")
print("Please wait a few minutes and run the program again.")