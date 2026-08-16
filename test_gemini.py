import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Load variables from .env
load_dotenv()


# Get the Gemini API key
api_key = os.getenv("GEMINI_API_KEY")


# Check whether the API key exists
if not api_key:
    raise ValueError(
        "GEMINI_API_KEY was not found. "
        "Please check your .env file."
    )


# Create the Gemini chat model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0,
    google_api_key=api_key,
)


# Send a simple test question
response = model.invoke(
    "Say hello and confirm that you are working."
)


# Display Gemini's response
print("\nGemini Response:")
print(response.content)