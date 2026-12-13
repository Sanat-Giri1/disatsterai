import os
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("LLM_MODEL", "gemini-2.5-flash")

if not api_key:
    raise ValueError("Gemini API key is missing. Check your .env file.")

# Connect to Gemini
client = genai.Client(api_key=api_key)

# Send test prompt
response = client.models.generate_content(
    model=model,
    contents="Reply with: Gemini connection successful!"
)

print("\nGemini Response:")
print(response.text)