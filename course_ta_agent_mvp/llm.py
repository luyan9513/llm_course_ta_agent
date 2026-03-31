from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

import certifi

from .config import DEFAULT_OPENROUTER_MODEL, ENV_PATH, OPENROUTER_API_URL


def load_env_file() -> None:
    if not ENV_PATH.exists():
        return

    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        os.environ.setdefault(key, value)


@dataclass
class OpenRouterConfig:
    api_key: str
    model: str
    app_name: str = "CourseTA Agent MVP"
    referer: str = "http://localhost"


class OpenRouterError(RuntimeError):
    pass


def build_ssl_context() -> ssl.SSLContext:
    # Use certifi explicitly so the app works reliably inside virtualenvs,
    # especially on macOS where the default certificate store is often incomplete.
    return ssl.create_default_context(cafile=certifi.where())


def get_openrouter_config(
    api_key: str | None = None,
    model: str | None = None,
) -> OpenRouterConfig:
    load_env_file()
    resolved_key = (api_key or os.getenv("OPENROUTER_API_KEY", "")).strip()
    resolved_model = (model or os.getenv("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL)).strip()

    return OpenRouterConfig(
        api_key=resolved_key,
        model=resolved_model or DEFAULT_OPENROUTER_MODEL,
        app_name=os.getenv("OPENROUTER_APP_NAME", "CourseTA Agent MVP"),
        referer=os.getenv("OPENROUTER_REFERER", "http://localhost"),
    )


def is_model_configured(api_key: str | None = None) -> bool:
    config = get_openrouter_config(api_key=api_key)
    return bool(config.api_key)


def chat_completion(
    messages: list[dict[str, str]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 900,
) -> dict[str, Any]:
    config = get_openrouter_config(api_key=api_key, model=model)
    if not config.api_key:
        raise OpenRouterError("Missing OPENROUTER_API_KEY. Set it in `.env` or in the Streamlit sidebar.")

    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        OPENROUTER_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": config.referer,
            "X-Title": config.app_name,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=90, context=build_ssl_context()) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        details = exc.read().decode("utf-8", errors="ignore")
        raise OpenRouterError(f"OpenRouter request failed with HTTP {exc.code}: {details}") from exc
    except urllib.error.URLError as exc:
        raise OpenRouterError(f"Failed to reach OpenRouter: {exc.reason}") from exc

    try:
        message = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise OpenRouterError(f"Unexpected OpenRouter response: {body}") from exc

    return {
        "content": message,
        "model": body.get("model", config.model),
        "usage": body.get("usage"),
        "raw": body,
    }
