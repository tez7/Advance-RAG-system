import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

def load_env():
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("❌ Missing GROQ_API_KEY in .env")
    return groq_api_key


def init_model(api_key: str):
    """Initialize Groq LLM model."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        api_key=api_key,
        temperature=0.3
    )
