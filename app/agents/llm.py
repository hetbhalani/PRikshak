import json
import os
import re
import time
from pathlib import Path
from typing import Any, TypeVar

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts" / "v1"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

_genai_client: genai.Client | None = None
_langfuse_client = None
_langfuse_checked = False

MODEL_COOLDOWN_SECONDS = 300.0  # Skip overloaded/rate-limited Gemini for 5 minutes
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


# Return the primary Gemini model name (defaults to fast, cheap flash-lite).
def get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


# Return the secondary Groq model name (defaults to Qwen free-tier model).
def get_groq_model() -> str:
    return os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip() or "qwen/qwen3.8-27b"


# Return the Groq API key if configured, else empty string.
def _get_groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()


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


# Strip optional <think> blocks or markdown fences from raw JSON text.
def _clean_json_text(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    return _CODE_FENCE_RE.sub("", cleaned).strip()


# Call primary Gemini with structured JSON output and short transient retries.
def _call_gemini_structured(
    system_prompt: str,
    user_content: str,
    schema: type[T],
    model: str,
) -> tuple[str, dict[str, int]]:
    client = _get_genai_client()
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.2,
                    max_output_tokens=4096,
                ),
            )
            usage: dict[str, int] = {}
            meta = getattr(response, "usage_metadata", None)
            if meta is not None:
                tokens_in = getattr(meta, "prompt_token_count", None)
                tokens_out = getattr(meta, "candidates_token_count", None)
                if isinstance(tokens_in, int):
                    usage["input"] = tokens_in
                if isinstance(tokens_out, int):
                    usage["output"] = tokens_out
            return response.text, usage
        except genai_errors.ServerError as exc:
            if exc.code in {500, 502, 503, 504} and attempt < 1:
                time.sleep(2)
                continue
            raise
        except genai_errors.ClientError as exc:
            if exc.code == 429 and attempt < 1:
                time.sleep(5)
                continue
            raise
    raise RuntimeError("Gemini structured call failed without a response")


# Call secondary Groq OpenAI-compatible endpoint with JSON schema guidance.
def _call_groq_structured(
    system_prompt: str,
    user_content: str,
    schema: type[T],
    model: str,
) -> tuple[str, dict[str, int]]:
    api_key = _get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in .env")

    schema_json = json.dumps(schema.model_json_schema())
    guided_system = (
        f"{system_prompt}\n\n"
        "Respond with ONLY a valid JSON object matching this exact JSON Schema:\n"
        f"{schema_json}"
    )

    resp = httpx.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": guided_system},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_tokens": 4096,
        },
        timeout=45.0,
    )
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    raw_text = data["choices"][0]["message"]["content"]

    usage: dict[str, int] = {}
    raw_usage = data.get("usage") or {}
    if isinstance(raw_usage.get("prompt_tokens"), int):
        usage["input"] = raw_usage["prompt_tokens"]
    if isinstance(raw_usage.get("completion_tokens"), int):
        usage["output"] = raw_usage["completion_tokens"]
    return _clean_json_text(raw_text), usage


# Record an optional Langfuse generation trace with provider and token usage details.
def _log_langfuse(
    *,
    trace_name: str,
    model: str,
    provider: str,
    prompt_ver: str,
    user_content: str,
    output_text: str,
    usage: dict[str, int],
) -> None:
    lf = get_langfuse()
    if lf is None:
        return
    try:
        with lf.start_as_current_observation(
            name=trace_name,
            as_type="generation",
            model=model,
            input=user_content[:2000],
            metadata={"provider": provider, "prompt_ver": prompt_ver},
        ) as obs:
            update_kwargs: dict[str, Any] = {"output": output_text[:2000]}
            if usage:
                update_kwargs["usage_details"] = usage
            obs.update(**update_kwargs)
        lf.flush()
    except Exception as exc:
        print(f"[langfuse] trace error: {exc}")


# Route structured LLM calls: Gemini flash-lite (primary) -> Groq Qwen (fallback).
def generate_structured(
    system_prompt: str,
    user_content: str,
    schema: type[T],
    *,
    trace_name: str = "llm_structured",
    prompt_ver: str = "v1",
) -> T:
    gemini_model = get_gemini_model()
    groq_model = get_groq_model()
    has_groq = bool(_get_groq_api_key())
    in_cooldown = time.monotonic() < _MODEL_COOLDOWN_UNTIL.get(gemini_model, 0.0)

    raw_text = ""
    usage: dict[str, int] = {}
    used_model = gemini_model
    used_provider = "gemini"

    if has_groq and in_cooldown:
        print(f"[llm] {gemini_model} in cooldown; routing straight to Groq ({groq_model})")
        raw_text, usage = _call_groq_structured(system_prompt, user_content, schema, groq_model)
        used_model = groq_model
        used_provider = "groq"
        parsed = schema.model_validate_json(_clean_json_text(raw_text))
    else:
        try:
            raw_text, usage = _call_gemini_structured(
                system_prompt, user_content, schema, gemini_model
            )
            parsed = schema.model_validate_json(_clean_json_text(raw_text))
            _MODEL_COOLDOWN_UNTIL.pop(gemini_model, None)
        except Exception as exc:
            is_transient = (
                isinstance(exc, genai_errors.ServerError) and exc.code in {500, 502, 503, 504}
            ) or (isinstance(exc, genai_errors.ClientError) and exc.code == 429)
            is_bad_json = exc.__class__.__name__ == "ValidationError"
            if not (has_groq and (is_transient or is_bad_json)):
                raise
            if is_transient:
                _MODEL_COOLDOWN_UNTIL[gemini_model] = time.monotonic() + MODEL_COOLDOWN_SECONDS
                print(f"[llm] {gemini_model} failed ({exc.code}); falling back to Groq ({groq_model})")
            else:
                print(f"[llm] {gemini_model} returned invalid JSON; falling back to Groq ({groq_model})")
            raw_text, usage = _call_groq_structured(system_prompt, user_content, schema, groq_model)
            parsed = schema.model_validate_json(_clean_json_text(raw_text))
            used_model = groq_model
            used_provider = "groq"

    _log_langfuse(
        trace_name=trace_name,
        model=used_model,
        provider=used_provider,
        prompt_ver=prompt_ver,
        user_content=user_content,
        output_text=raw_text,
        usage=usage,
    )
    return parsed
