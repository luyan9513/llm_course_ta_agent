from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import CHAT_HISTORY_PATH


CHAT_STORE_VERSION = 1


def _normalize_message(message: Any) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return None
    role = str(message.get("role", "")).strip()
    content = str(message.get("content", "")).strip()
    if role not in {"user", "assistant"} or not content:
        return None

    normalized = {
        "role": role,
        "content": content,
    }
    response_payload = message.get("response_payload")
    if isinstance(response_payload, dict):
        normalized["response_payload"] = response_payload
    return normalized


def _normalize_chat(chat: Any) -> dict[str, Any] | None:
    if not isinstance(chat, dict):
        return None

    chat_id = str(chat.get("id", "")).strip()
    if not chat_id:
        return None

    messages = []
    for message in chat.get("messages", []):
        normalized_message = _normalize_message(message)
        if normalized_message is not None:
            messages.append(normalized_message)

    return {
        "id": chat_id,
        "title": str(chat.get("title", "New Chat")).strip() or "New Chat",
        "messages": messages,
        "created_at": str(chat.get("created_at", "")).strip(),
        "updated_at": str(chat.get("updated_at", "")).strip(),
        "last_state": None,
    }


def _default_payload() -> dict[str, Any]:
    return {
        "version": CHAT_STORE_VERSION,
        "active_chat_id": None,
        "chats": [],
    }


def load_chat_store(path: Path = CHAT_HISTORY_PATH) -> dict[str, Any]:
    if not path.exists():
        return _default_payload()

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _default_payload()

    chats = []
    for chat in payload.get("chats", []):
        normalized_chat = _normalize_chat(chat)
        if normalized_chat is not None:
            chats.append(normalized_chat)

    active_chat_id = str(payload.get("active_chat_id", "")).strip() or None
    if active_chat_id and not any(chat["id"] == active_chat_id for chat in chats):
        active_chat_id = chats[0]["id"] if chats else None

    return {
        "version": CHAT_STORE_VERSION,
        "active_chat_id": active_chat_id,
        "chats": chats,
    }


def save_chat_store(
    chats: list[dict[str, Any]],
    active_chat_id: str | None,
    path: Path = CHAT_HISTORY_PATH,
) -> None:
    normalized_chats = []
    for chat in chats:
        normalized_chat = _normalize_chat(chat)
        if normalized_chat is not None:
            normalized_chats.append(normalized_chat)

    if active_chat_id and not any(chat["id"] == active_chat_id for chat in normalized_chats):
        active_chat_id = normalized_chats[0]["id"] if normalized_chats else None

    payload = {
        "version": CHAT_STORE_VERSION,
        "active_chat_id": active_chat_id,
        "chats": normalized_chats,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    temp_path.replace(path)
