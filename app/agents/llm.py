import os
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts" / "v1"

_genai_client: genai.Client | None = None
_langfuse_client = None
_langfuse_checked = False


# Return the configured Gemini model name (defaults to free-tier flash).
def get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"


# Return a shared Gemini client instance.
def _get_genai_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client


# Return an optional Langfuse client if keys are configured, else None.
def get_langfuse():
    global _langfuse_client, _langfuse_checked
    if _langfuse_checked:
        return _langfuse_client
    _langfuse_checked = True

    pub = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    sec = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not pub or not sec:
        return None

    try:
        from langfuse import Langfuse

        _langfuse_client = Langfuse(
            public_key=pub,
            secret_key=sec,
            host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").strip(),
        )
    except Exception as exc:
        print(f"[langfuse] disabled due to init error: {exc}")
        _langfuse_client = None
    return _langfuse_client


# Load a versioned prompt template from app/prompts/v1/.
def load_prompt(name: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    return path.read_text(encoding="utf-8")


# Call Gemini with a Pydantic schema and return a validated model instance.
def generate_structured(
    system_prompt: str,
    user_content: str,
    schema: type[T],
    *,
    trace_name: str = "gemini_structured",
) -> T:
    client = _get_genai_client()
    model = get_gemini_model()

    response = client.models.generate_content(
        model=model,
        contents=user_content,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.2,
        ),
    )

    parsed = schema.model_validate_json(response.text)

    lf = get_langfuse()
    if lf is not None:
        try:
            with lf.start_as_current_span(name=trace_name):
                pass
            lf.flush()
        except Exception:
            pass

    return parsed
