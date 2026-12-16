from openai import OpenAI
from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    timeout=30.0
)
