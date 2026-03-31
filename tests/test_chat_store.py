from pathlib import Path

from course_ta_agent_mvp.chat_store import load_chat_store, save_chat_store


def test_chat_store_persists_chats_and_active_id(tmp_path: Path) -> None:
    path = tmp_path / "chat_history.json"
    chats = [
        {
            "id": "chat-1",
            "title": "Function Calling Review",
            "messages": [
                {"role": "user", "content": "What is function calling?"},
                {
                    "role": "assistant",
                    "content": "A model can decide to call a function.",
                    "response_payload": {"title": "Function Calling"},
                },
            ],
            "created_at": "2026-03-31 12:00:00",
            "updated_at": "2026-03-31 12:05:00",
            "last_state": {"ignored": True},
        }
    ]

    save_chat_store(chats, "chat-1", path)
    restored = load_chat_store(path)

    assert restored["active_chat_id"] == "chat-1"
    assert len(restored["chats"]) == 1
    assert restored["chats"][0]["title"] == "Function Calling Review"
    assert restored["chats"][0]["messages"][1]["response_payload"]["title"] == "Function Calling"
    assert restored["chats"][0]["last_state"] is None


def test_chat_store_recovers_when_active_id_is_missing(tmp_path: Path) -> None:
    path = tmp_path / "chat_history.json"
    chats = [
        {
            "id": "chat-1",
            "title": "Chat One",
            "messages": [{"role": "user", "content": "Question one"}],
            "created_at": "2026-03-31 12:00:00",
            "updated_at": "2026-03-31 12:01:00",
        },
        {
            "id": "chat-2",
            "title": "Chat Two",
            "messages": [{"role": "user", "content": "Question two"}],
            "created_at": "2026-03-31 12:02:00",
            "updated_at": "2026-03-31 12:03:00",
        },
    ]

    save_chat_store(chats, "chat-does-not-exist", path)
    restored = load_chat_store(path)

    assert restored["active_chat_id"] == "chat-1"
    assert [chat["id"] for chat in restored["chats"]] == ["chat-1", "chat-2"]
