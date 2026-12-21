import os
import time
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts" / "v1"

_genai_client: genai.Client | None = None
_langfuse_client = None
_langfuse_checked = False

MODEL_COOLDOWN_SECONDS = 300.0  # Skip overloaded/rate-limited models for 5 minutes
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}


# Return the configured Gemini model name (defaults to free-tier flash).
def get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"


# Return an optional fallback Gemini model for temporary 503/429 outages.
def get_fallback_model() -> str | None:
    model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    return model or None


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
    primary_model = get_gemini_model()
    fallback_model = get_fallback_model()
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    response = None
    used_model = primary_model
    last_exc: Exception | None = None

    for model_idx, model in enumerate(models_to_try):
        has_fallback = model_idx < len(models_to_try) - 1
        if has_fallback and time.monotonic() < _MODEL_COOLDOWN_UNTIL.get(model, 0.0):
            print(f"[llm] {model} in cooldown; skipping straight to {models_to_try[model_idx + 1]}")
            continue
        for attempt in range(3):
            try:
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
                used_model = model
                _MODEL_COOLDOWN_UNTIL.pop(model, None)
                break
            except genai_errors.ServerError as exc:
                last_exc = exc
                if exc.code in {500, 502, 503, 504} and attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                if exc.code in {500, 502, 503, 504} and has_fallback:
                    _MODEL_COOLDOWN_UNTIL[model] = time.monotonic() + MODEL_COOLDOWN_SECONDS
                    print(f"[llm] {model} returned {exc.code}; cooling down & falling back to {models_to_try[model_idx + 1]}")
                    break
                raise
            except genai_errors.ClientError as exc:
                last_exc = exc
                if exc.code == 429 and attempt < 2:
                    time.sleep(15)
                    continue
                if exc.code == 429 and has_fallback:
                    _MODEL_COOLDOWN_UNTIL[model] = time.monotonic() + MODEL_COOLDOWN_SECONDS
                    print(f"[llm] {model} rate-limited (429); cooling down & falling back to {models_to_try[model_idx + 1]}")
                    break
                raise
        if response is not None:
            break

    if response is None:
        raise last_exc or RuntimeError("LLM generation failed with no response")

    parsed = schema.model_validate_json(response.text)

    lf = get_langfuse()
    if lf is not None:
        try:
            with lf.start_as_current_observation(
                name=trace_name,
                as_type="generation",
                model=used_model,
                input=user_content[:2000],
            ) as obs:
                obs.update(output=response.text[:2000])
            lf.flush()
        except Exception as exc:
            print(f"[langfuse] trace error: {exc}")

    return parsed
