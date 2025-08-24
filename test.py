from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

# Load .env file
load_dotenv()

hf_api_key = os.getenv("HUGGINGFACE_API_KEY")
llm_model = "mistralai/Mistral-7B-Instruct-v0.2"

if not hf_api_key:
    raise ValueError("❌ HUGGINGFACE_API_KEY not found. Please set it in .env file.")

client = InferenceClient(model=llm_model, token=hf_api_key)

# Use chat_completion instead of text_generation
resp = client.chat_completion(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a short story about a dragon who learns to cook."}
    ],
    max_tokens=200,
    temperature=0.7,
)

print("Generated Text:\n", resp.choices[0].message["content"])
