import os
import time
from typing import Callable, Dict, Tuple
from dotenv import load_dotenv
from google import genai
from groq import Groq

from src.models import ModelOutput, ValidationResult
from src.validator.json_validator import validate_json

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def call_gemini(
    prompt: str,
    prompt_version: str,
    model_id: str = DEFAULT_GEMINI_MODEL,
    max_api_retries: int = 3,
) -> ModelOutput:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Thiếu GEMINI_API_KEY trong file .env")

    client = genai.Client(api_key=api_key)
    last_err = None

    for attempt in range(max_api_retries):
        try:
            t0 = time.perf_counter()
            resp = client.models.generate_content(model=model_id, contents=prompt)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            usage = getattr(resp, "usage_metadata", None)
            tokens = getattr(usage, "total_token_count", 0) or 0
            return ModelOutput(
                model_name=model_id,
                prompt_version=prompt_version,
                raw_text=resp.text or "",
                latency_ms=latency_ms,
                tokens_used=tokens,
            )
        except Exception as e:
            last_err = e
            if any(code in str(e) for code in ("503", "UNAVAILABLE", "429")):
                time.sleep(2 * (attempt + 1))  # Chờ 2s -> 4s -> 6s rồi thử lại
                continue
            raise

    raise RuntimeError(f"Model {model_id} đang quá tải sau {max_api_retries} lần thử: {last_err}")


def call_groq(prompt: str, prompt_version: str, model_id: str = "openai/gpt-oss-120b") -> ModelOutput:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Thiếu GROQ_API_KEY trong file .env")

    client = Groq(api_key=api_key)
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    usage = getattr(resp, "usage", None)
    tokens = getattr(usage, "total_tokens", 0) or 0
    text = resp.choices[0].message.content or ""

    return ModelOutput(
        model_name=model_id,
        prompt_version=prompt_version,
        raw_text=text,
        latency_ms=latency_ms,
        tokens_used=tokens,
    )


MODEL_RUNNERS: Dict[str, Callable[[str, str], ModelOutput]] = {
    "gemini": call_gemini,
    "groq": call_groq,
}


def run_model_with_retry(
    provider: str,
    prompt: str,
    prompt_version: str,
    max_retries: int = 2,
) -> Tuple[ModelOutput, ValidationResult]:
    if provider not in MODEL_RUNNERS:
        raise ValueError(f"Provider không hợp lệ: {provider}")

    runner_fn = MODEL_RUNNERS[provider]
    current_prompt = prompt
    last_out, last_val = None, None

    for attempt in range(max_retries + 1):
        out = runner_fn(current_prompt, prompt_version)
        val = validate_json(out.raw_text, retries_used=attempt)
        last_out, last_val = out, val
        if val.is_valid:
            return out, val
        current_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANT: Your previous response failed JSON validation ({val.error_type}: {val.error_message}). "
            f"Return ONLY one valid raw JSON object strictly matching the schema."
        )

    return last_out, last_val