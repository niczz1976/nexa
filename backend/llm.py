import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLAMA_MODEL = "meta-llama/llama-3.3-70b-instruct"


def get_openrouter_client() -> OpenAI:
    """Create an OpenAI-compatible client pointed at OpenRouter."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key or api_key == "your_openrouter_api_key_here":
        raise ValueError(
            "OPENROUTER_API_KEY is missing or still set to placeholder in D:\\Nexa\\backend\\.env."
        )

    return OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
    )


def generate_llm_response(
    prompt: str,
    system_prompt: str = "You are Nexa, a helpful AI assistant.",
    model: str | None = None,
    temperature: float = 0.2,
) -> str:
    """Send a system + user prompt to a Meta Llama model via OpenRouter and return the reply text."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise ValueError("Prompt cannot be empty.")

    client = get_openrouter_client()
    selected_model = (model or os.getenv("OPENROUTER_MODEL") or DEFAULT_LLAMA_MODEL).strip()

    extra_headers: dict[str, str] = {}
    site_url = os.getenv("OPENROUTER_SITE_URL", "").strip()
    app_name = os.getenv("OPENROUTER_APP_NAME", "Nexa").strip()
    if site_url:
        extra_headers["HTTP-Referer"] = site_url
    if app_name:
        extra_headers["X-Title"] = app_name

    response = client.chat.completions.create(
        model=selected_model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": cleaned_prompt},
        ],
        extra_headers=extra_headers if extra_headers else None,
    )

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenRouter returned an empty response.")

    return content.strip()