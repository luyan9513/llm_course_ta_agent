from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st

from course_ta_agent_mvp.config import MATERIALS_ROOT, UPLOAD_EXTENSIONS
from course_ta_agent_mvp.chat_store import load_chat_store, save_chat_store
from course_ta_agent_mvp.knowledge_base import CourseKnowledgeBase
from course_ta_agent_mvp.llm import get_openrouter_config, is_model_configured
from course_ta_agent_mvp.workflow import run_workflow


st.set_page_config(page_title="CourseTA Agent MVP", layout="wide")


@st.cache_resource(show_spinner=False)
def load_knowledge_base(refresh_token: int) -> CourseKnowledgeBase:
    return CourseKnowledgeBase.load(force_rebuild=refresh_token > 0)


def ensure_materials_dir() -> None:
    MATERIALS_ROOT.mkdir(parents=True, exist_ok=True)


def save_uploaded_files(uploaded_files) -> list[str]:
    ensure_materials_dir()
    saved_paths: list[str] = []
    for uploaded in uploaded_files:
        filename = Path(uploaded.name).name
        destination = MATERIALS_ROOT / filename
        destination.write_bytes(uploaded.getbuffer())
        saved_paths.append(str(destination.relative_to(MATERIALS_ROOT.parent)))
    return saved_paths


def render_response(record: dict) -> None:
    payload = record.get("response_payload")
    if not payload:
        st.markdown(record["content"])
        return

    if payload.get("title"):
        st.subheader(payload["title"])
    if payload.get("summary"):
        st.markdown(payload["summary"])

    for section in payload.get("sections", []):
        heading = section.get("heading", "").strip()
        items = section.get("items", [])
        if heading:
            st.markdown(f"**{heading}**")
        if items:
            st.markdown("\n".join(f"- {item}" for item in items))

    table = payload.get("table")
    if table:
        if table.get("title"):
            st.markdown(f"**{table['title']}**")
        columns = table["columns"]
        rows = table["rows"]
        table_rows = []
        for row in rows:
            table_rows.append(
                {
                    column: row[index] if index < len(row) else ""
                    for index, column in enumerate(columns)
                }
            )
        st.table(table_rows)

    sources = payload.get("sources", [])
    if sources:
        st.markdown("**Sources**")
        st.markdown("\n".join(f"- `{source}`" for source in sources))


def create_chat(title: str = "New Chat") -> dict:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "id": str(uuid4()),
        "title": title,
        "messages": [],
        "created_at": timestamp,
        "updated_at": timestamp,
        "last_state": None,
    }


def persist_chats() -> None:
    save_chat_store(st.session_state.chats, st.session_state.active_chat_id)


def sanitize_filename(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip().lower())
    normalized = re.sub(r"-{2,}", "-", normalized).strip("-")
    return normalized or "chat"


def export_chat_markdown(chat: dict) -> str:
    lines = [
        f"# {chat['title']}",
        "",
        f"- Created at: {chat['created_at']}",
        f"- Updated at: {chat['updated_at']}",
        "",
    ]
    for message in chat["messages"]:
        role = message["role"].capitalize()
        lines.append(f"## {role}")
        lines.append("")
        lines.append(message["content"])
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def initialize_session_state() -> None:
    if "refresh_token" not in st.session_state:
        st.session_state.refresh_token = 0
    if "openrouter_api_key" not in st.session_state:
        st.session_state.openrouter_api_key = ""
    if "openrouter_model" not in st.session_state:
        st.session_state.openrouter_model = get_openrouter_config().model
    if "chats" not in st.session_state:
        stored_state = load_chat_store()
        if stored_state["chats"]:
            st.session_state.chats = stored_state["chats"]
            st.session_state.active_chat_id = stored_state["active_chat_id"] or stored_state["chats"][0]["id"]
        else:
            first_chat = create_chat()
            st.session_state.chats = [first_chat]
            st.session_state.active_chat_id = first_chat["id"]
            persist_chats()


def get_active_chat() -> dict:
    active_chat_id = st.session_state.active_chat_id
    for chat in st.session_state.chats:
        if chat["id"] == active_chat_id:
            return chat
    first_chat = create_chat()
    st.session_state.chats = [first_chat]
    st.session_state.active_chat_id = first_chat["id"]
    return first_chat


def set_active_chat(chat_id: str) -> None:
    st.session_state.active_chat_id = chat_id
    persist_chats()


def start_new_chat() -> None:
    new_chat = create_chat()
    st.session_state.chats.insert(0, new_chat)
    st.session_state.active_chat_id = new_chat["id"]
    persist_chats()


def rename_active_chat(title: str) -> None:
    chat = get_active_chat()
    normalized_title = title.strip()[:80] or "New Chat"
    chat["title"] = normalized_title
    chat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    persist_chats()


def delete_active_chat() -> None:
    active_chat_id = st.session_state.active_chat_id
    remaining_chats = [chat for chat in st.session_state.chats if chat["id"] != active_chat_id]
    if not remaining_chats:
        replacement_chat = create_chat()
        remaining_chats = [replacement_chat]
        st.session_state.active_chat_id = replacement_chat["id"]
    else:
        st.session_state.active_chat_id = remaining_chats[0]["id"]
    st.session_state.chats = remaining_chats
    persist_chats()


def clear_all_chats() -> None:
    replacement_chat = create_chat()
    st.session_state.chats = [replacement_chat]
    st.session_state.active_chat_id = replacement_chat["id"]
    persist_chats()


def update_chat_title(chat: dict, prompt: str) -> None:
    if chat["title"] != "New Chat" or chat["messages"]:
        return
    title = prompt.strip()[:48]
    chat["title"] = title if title else "New Chat"
    persist_chats()


def append_message(chat: dict, message: dict) -> None:
    chat["messages"].append(message)
    chat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    persist_chats()


def progress_label(stage: str) -> str:
    labels = {
        "route": "Routing query",
        "retrieve": "Retrieving context",
        "generate": "Generating answer",
        "review": "Reviewing answer",
        "finalize": "Finalizing response",
    }
    return labels.get(stage, "Running workflow")


initialize_session_state()


with st.sidebar:
    st.title("CourseTA Agent MVP")
    st.caption("Grounded on local `slides/`, `lab/`, and `materials/`.")
    st.session_state.openrouter_api_key = st.text_input(
        "OpenRouter API Key",
        value=st.session_state.openrouter_api_key,
        type="password",
        help="If left blank, the app will try `OPENROUTER_API_KEY` from `.env`.",
    ).strip()
    st.session_state.openrouter_model = st.text_input(
        "OpenRouter Model",
        value=st.session_state.openrouter_model,
        help="Example: `openai/gpt-4o-mini`, `anthropic/claude-3.5-sonnet`, `google/gemini-2.0-flash-001`.",
    ).strip()
    st.markdown("---")
    st.subheader("Chat List")
    st.caption("Switch between saved conversations or start a new one.")
    if st.button("New Chat", use_container_width=True):
        start_new_chat()
        st.rerun()
    for chat in st.session_state.chats:
        button_label = chat["title"]
        if chat["id"] == st.session_state.active_chat_id:
            button_label = f"• {button_label}"
        if st.button(button_label, key=f"chat-{chat['id']}", use_container_width=True):
            set_active_chat(chat["id"])
            st.rerun()

    active_chat = get_active_chat()

    st.markdown("---")
    st.subheader("Chat Actions")
    st.caption("Rename, export, or remove the active conversation.")
    rename_value = st.text_input(
        "Chat Title",
        value=active_chat["title"],
        key=f"rename-{active_chat['id']}",
    )
    if st.button("Rename Chat", use_container_width=True):
        rename_active_chat(rename_value)
        st.rerun()
    st.download_button(
        "Export Chat",
        data=export_chat_markdown(active_chat),
        file_name=f"{sanitize_filename(active_chat['title'])}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    if st.button("Delete Chat", use_container_width=True):
        delete_active_chat()
        st.rerun()
    if st.button("Clear All Chats", use_container_width=True):
        clear_all_chats()
        st.rerun()

    st.markdown("---")
    st.subheader("Knowledge Base")
    st.caption("Upload new materials or rebuild the local index.")
    uploaded_files = st.file_uploader(
        "Upload Additional Materials",
        type=list(UPLOAD_EXTENSIONS),
        accept_multiple_files=True,
        help="Supported file types: PDF, MD, TXT, and PY. Uploaded files are saved into `materials/` and indexed after rebuild.",
    )
    if st.button("Add Files to Knowledge Base", use_container_width=True):
        if uploaded_files:
            saved_paths = save_uploaded_files(uploaded_files)
            st.session_state.refresh_token += 1
            st.cache_resource.clear()
            st.session_state["upload_notice"] = saved_paths
            st.rerun()
        else:
            st.warning("Select at least one file before adding materials.")
    if st.button("Rebuild Knowledge Base", use_container_width=True):
        st.session_state.refresh_token += 1
        st.cache_resource.clear()
        st.rerun()


kb = load_knowledge_base(st.session_state.refresh_token)
stats = kb.stats()
active_chat = get_active_chat()


with st.sidebar:
    st.markdown("---")
    st.subheader("System Status")
    st.write(
        {
            "configured": is_model_configured(st.session_state.openrouter_api_key),
            "model": st.session_state.openrouter_model,
        }
    )
    st.markdown("**Knowledge Base Stats**")
    st.write(
        {
            "chunks": stats["chunks"],
            "slides": stats["slide_chunks"],
            "labs": stats["lab_chunks"],
            "materials": stats["material_chunks"],
        }
    )
    ensure_materials_dir()
    material_files = sorted(path.name for path in MATERIALS_ROOT.iterdir() if path.is_file()) if MATERIALS_ROOT.exists() else []
    st.markdown("**Material Files**")
    if material_files:
        st.markdown("\n".join(f"- `{name}`" for name in material_files[:10]))
    else:
        st.caption("No uploaded materials yet.")
    st.markdown("**Suggested Prompts**")
    st.markdown("- What is the difference between RAG and fine-tuning?")
    st.markdown("- Explain how tool calling works in Lab8.")
    st.markdown("- Propose an LLM course project based on the labs.")


st.title("CourseTA Agent MVP")
st.markdown(
    "A lightweight course assistant that routes your question to a tutor, lab coach, or project advisor, "
    "then answers using grounded snippets from the local course materials."
)
st.caption(f"Active chat: {active_chat['title']}")

if "upload_notice" in st.session_state:
    st.success("Added files to the knowledge base: " + ", ".join(st.session_state.pop("upload_notice")))

for message in active_chat["messages"]:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_response(message)
        else:
            st.markdown(message["content"])

if prompt := st.chat_input("Ask about the course, a lab, or a project idea"):
    update_chat_title(active_chat, prompt)
    user_message = {"role": "user", "content": prompt}
    append_message(active_chat, user_message)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status = st.status("Starting workflow...", expanded=True)

        def progress_callback(stage: str, detail: str) -> None:
            status.update(label=progress_label(stage), state="running", expanded=True)
            status.write(detail)

        state = run_workflow(
            prompt,
            kb,
            active_chat["messages"][:-1],
            api_key=st.session_state.openrouter_api_key,
            model=st.session_state.openrouter_model,
            progress_callback=progress_callback,
        )
        status.update(label="Workflow complete", state="complete", expanded=False)
        render_response(
            {
                "content": state["answer"],
                "response_payload": state.get("response_payload"),
            }
        )

        with st.expander("Workflow Trace", expanded=False):
            st.write(
                {
                    "route": state["route"],
                    "history_used": state["history_used"],
                    "review_notes": state["review_notes"],
                    "llm_meta": state["llm_meta"],
                    "has_structured_payload": bool(state.get("response_payload")),
                }
            )

        with st.expander("Retrieved Evidence", expanded=False):
            for result in state["results"]:
                st.markdown(f"**{result.citation}**  \nScore: `{result.score:.2f}`")
                st.code(result.text[:800])

    assistant_message = {
        "role": "assistant",
        "content": state["answer"],
        "response_payload": state.get("response_payload"),
    }
    append_message(active_chat, assistant_message)
    active_chat["last_state"] = state
