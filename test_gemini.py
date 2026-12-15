import os

from dotenv import load_dotenv
from google import genai


# 1. Load environment variables
load_dotenv()


# 2. Retrieve the API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found")


# 3. Create the Gemini client
client = genai.Client(api_key=api_key)


# 4. Send a test prompt
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain Retrieval-Augmented Generation (RAG) in two sentences.",
)


# 5. Display the response
print("Gemini connection successful!")
print("\nResponse:")
print(response.text)
