from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

load_dotenv()

def get_llm():
    api_key  = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model    = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    if not api_key:
        print("⚠ WARNING: OPENAI_API_KEY not set in .env")

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
    )
