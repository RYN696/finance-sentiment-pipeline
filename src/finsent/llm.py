"""One entry point for every LLM call, whatever runs the model.

Ollama, Groq and Gemini all expose an OpenAI-compatible chat API, so a single client covers
them: the provider only changes the base URL and the API key. The provider is chosen in .env
(LLM_PROVIDER, and JUDGE_PROVIDER for the judge), so the same code runs on a laptop, on a
free Kaggle GPU or on a hosted API.

Rate-limit errors are retried with exponential backoff by the client. When a quota is used up,
the run stops with a clear message; continue it later with --resume.
"""
import os
from functools import lru_cache

import openai
from openai import OpenAI

from finsent.config import LLM_PROVIDER, LLM_SEED, LLM_TEMPERATURE

PROVIDERS = {
    "ollama": {
        # Ollama ignores the API key, but the client requires one
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key_env": None,
        # Hosted APIs do not guarantee reproducible sampling, so the seed is only sent to Ollama
        "supports_seed": True,
        # Can constrain the answer to a JSON schema; otherwise only "valid JSON" is requested
        "supports_json_schema": True,
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "api_key_env": "GROQ_API_KEY",
        "supports_seed": False,
        # Only some Groq models accept a schema, while all accept plain JSON mode
        "supports_json_schema": False,
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
        "supports_seed": False,
        "supports_json_schema": True,
    },
}

# Retries with exponential backoff (honouring the provider's Retry-After header) on rate limits,
# timeouts and server errors. Local models on a small GPU can take minutes per answer.
MAX_RETRIES = 6
TIMEOUT_SECONDS = 600


class LLMError(RuntimeError):
    """An LLM call failed in a way that needs the user's action (start Ollama, add a key, wait for a quota)."""


@lru_cache(maxsize=None)
def get_client(provider):
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown LLM provider '{provider}'. Choose one of: {', '.join(PROVIDERS)}")
    settings = PROVIDERS[provider]

    api_key = "ollama"
    if settings["api_key_env"]:
        api_key = os.getenv(settings["api_key_env"])
        if not api_key:
            raise LLMError(f"{settings['api_key_env']} is not set. Add it to .env to use the '{provider}' provider.")

    return OpenAI(api_key=api_key, base_url=settings["base_url"],
                  max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS)


def generate(prompt, model, provider=None, json_schema=None):
    """Sends one prompt and returns the model's answer as text.
    With json_schema (a JSON schema dict), the answer is constrained to JSON of that shape where the
    provider supports it, and to plain JSON otherwise; the caller still validates it."""
    provider = provider or LLM_PROVIDER
    client = get_client(provider)

    params = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": LLM_TEMPERATURE,
    }
    if PROVIDERS[provider]["supports_seed"]:
        params["seed"] = LLM_SEED
    if json_schema is not None:
        if PROVIDERS[provider]["supports_json_schema"]:
            params["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "response", "schema": json_schema}}
        else:
            params["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**params)
    except openai.RateLimitError as error:
        raise LLMError(f"{provider}: rate limit or quota reached for '{model}'. "
                       f"Wait for the quota to reset, then continue the run with --resume.") from error
    except openai.APITimeoutError as error:
        raise LLMError(f"{provider}: no answer from '{model}' after {TIMEOUT_SECONDS} s.") from error
    except openai.APIConnectionError as error:
        hint = " Is Ollama running?" if provider == "ollama" else ""
        raise LLMError(f"{provider}: cannot reach {PROVIDERS[provider]['base_url']}.{hint}") from error
    except openai.AuthenticationError as error:
        raise LLMError(f"{provider}: the API key was rejected. Check {PROVIDERS[provider]['api_key_env']} in .env.") from error
    except openai.NotFoundError as error:
        hint = f" Download it with: ollama pull {model}" if provider == "ollama" else ""
        raise LLMError(f"{provider}: model '{model}' was not found.{hint}") from error

    return response.choices[0].message.content or ""
