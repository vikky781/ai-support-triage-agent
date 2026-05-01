"""
LLM abstraction layer — wraps Gemini and Groq APIs with retry logic,
structured output, and model routing.
"""
import json
import time
import logging
from typing import Optional

import google.generativeai as genai
from groq import Groq

from config import (
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    GEMINI_FLASH_MODEL,
    GEMINI_PRO_MODEL,
    GROQ_FAST_MODEL,
    GROQ_SCOUT_MODEL,
    TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    RETRY_ATTEMPTS,
    RETRY_DELAY_SECONDS,
    GEMINI_COOLDOWN_SECONDS,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Initialize API clients
# ---------------------------------------------------------------------------
genai.configure(api_key=GOOGLE_API_KEY)

_groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ---------------------------------------------------------------------------
# Gemini wrapper
# ---------------------------------------------------------------------------
def call_gemini(
    prompt: str,
    system_prompt: str = "",
    model_name: str = GEMINI_FLASH_MODEL,
    temperature: float = TEMPERATURE,
    json_mode: bool = True,
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> str:
    """
    Call a Gemini model via Google AI Studio.

    Args:
        prompt: The user prompt / main content.
        system_prompt: Optional system instruction.
        model_name: Gemini model ID.
        temperature: Sampling temperature (0.0 = deterministic).
        json_mode: If True, request JSON output.
        max_tokens: Maximum output tokens.

    Returns:
        The model's text response.

    Raises:
        RuntimeError: After all retries are exhausted.
    """
    model = genai.GenerativeModel(
        model_name=model_name,
        system_instruction=system_prompt if system_prompt else None,
    )

    gen_config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    if json_mode:
        gen_config.response_mime_type = "application/json"

    last_error = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = model.generate_content(
                prompt,
                generation_config=gen_config,
            )
            # Handle safety blocks
            if not response.candidates:
                logger.warning("Gemini returned no candidates (safety block). Attempt %d/%d", attempt, RETRY_ATTEMPTS)
                last_error = RuntimeError("Gemini safety block — no candidates returned")
                time.sleep(RETRY_DELAY_SECONDS * attempt)
                continue

            text = response.text
            if text:
                # Cooldown to respect free tier RPM limits
                time.sleep(GEMINI_COOLDOWN_SECONDS)
                return text.strip()
            else:
                logger.warning("Gemini returned empty text. Attempt %d/%d", attempt, RETRY_ATTEMPTS)
                last_error = RuntimeError("Gemini returned empty text")
                time.sleep(RETRY_DELAY_SECONDS * attempt)
                continue

        except Exception as e:
            last_error = e
            logger.warning("Gemini API error (attempt %d/%d): %s", attempt, RETRY_ATTEMPTS, str(e))
            if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                # Rate limit — wait longer
                wait = RETRY_DELAY_SECONDS * attempt * 3
                logger.info("Rate limited. Waiting %ds before retry...", wait)
                time.sleep(wait)
            else:
                time.sleep(RETRY_DELAY_SECONDS * attempt)

    raise RuntimeError(f"Gemini call failed after {RETRY_ATTEMPTS} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Groq wrapper
# ---------------------------------------------------------------------------
def call_groq(
    prompt: str,
    system_prompt: str = "",
    model_name: str = GROQ_FAST_MODEL,
    temperature: float = TEMPERATURE,
    json_mode: bool = True,
    max_tokens: int = MAX_OUTPUT_TOKENS,
) -> str:
    """
    Call a model via Groq's API.

    Args:
        prompt: The user prompt.
        system_prompt: Optional system message.
        model_name: Groq model ID.
        temperature: Sampling temperature.
        json_mode: If True, request JSON output.
        max_tokens: Maximum output tokens.

    Returns:
        The model's text response.

    Raises:
        RuntimeError: After all retries are exhausted.
    """
    if _groq_client is None:
        raise RuntimeError("Groq API key not configured. Set GROQ_API_KEY in .env")

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response_format = {"type": "json_object"} if json_mode else None

    last_error = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = _groq_client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
            text = response.choices[0].message.content
            if text:
                return text.strip()
            else:
                last_error = RuntimeError("Groq returned empty response")
                time.sleep(RETRY_DELAY_SECONDS * attempt)

        except Exception as e:
            last_error = e
            logger.warning("Groq API error (attempt %d/%d): %s", attempt, RETRY_ATTEMPTS, str(e))
            if "429" in str(e) or "rate_limit" in str(e).lower():
                wait = RETRY_DELAY_SECONDS * attempt * 3
                logger.info("Rate limited. Waiting %ds before retry...", wait)
                time.sleep(wait)
            else:
                time.sleep(RETRY_DELAY_SECONDS * attempt)

    raise RuntimeError(f"Groq call failed after {RETRY_ATTEMPTS} attempts: {last_error}")


# ---------------------------------------------------------------------------
# Unified interface with fallback
# ---------------------------------------------------------------------------
def call_llm(
    prompt: str,
    system_prompt: str = "",
    provider: str = "gemini",
    model_tier: str = "fast",
    json_mode: bool = True,
) -> str:
    """
    Unified LLM call with automatic fallback.

    Args:
        prompt: The main prompt.
        system_prompt: System instructions.
        provider: "gemini" or "groq".
        model_tier: "fast" (Flash/8B), "standard" (Flash/Scout), or "heavy" (Pro/70B).
        json_mode: Whether to request JSON output.

    Returns:
        The model's text response.
    """
    model_map = {
        "gemini": {
            "fast": GEMINI_FLASH_MODEL,
            "standard": GEMINI_FLASH_MODEL,
            "heavy": GEMINI_PRO_MODEL,
        },
        "groq": {
            "fast": GROQ_FAST_MODEL,
            "standard": GROQ_SCOUT_MODEL,
            "heavy": GROQ_SCOUT_MODEL,
        },
    }

    model_name = model_map.get(provider, {}).get(model_tier, GEMINI_FLASH_MODEL)

    try:
        if provider == "gemini":
            return call_gemini(prompt, system_prompt, model_name, json_mode=json_mode)
        else:
            return call_groq(prompt, system_prompt, model_name, json_mode=json_mode)
    except RuntimeError:
        # Fallback: if Gemini fails, try Groq; if Groq fails, try Gemini
        fallback = "groq" if provider == "gemini" else "gemini"
        fallback_model = model_map.get(fallback, {}).get(model_tier, GROQ_SCOUT_MODEL)
        logger.warning("Primary provider '%s' failed. Falling back to '%s' (%s)", provider, fallback, fallback_model)

        if fallback == "gemini":
            return call_gemini(prompt, system_prompt, fallback_model, json_mode=json_mode)
        else:
            return call_groq(prompt, system_prompt, fallback_model, json_mode=json_mode)


# ---------------------------------------------------------------------------
# JSON parsing helper
# ---------------------------------------------------------------------------
def parse_json_response(text: str) -> dict:
    """
    Parse a JSON response from an LLM, handling common issues like
    markdown code fences, trailing commas, etc.
    """
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error("JSON parse error: %s\nRaw text: %s", e, text[:500])
        raise ValueError(f"Failed to parse LLM response as JSON: {e}") from e
