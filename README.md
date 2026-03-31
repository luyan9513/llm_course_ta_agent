# CourseTA Agent

CourseTA Agent is a course-grounded LLM agent for the IS6620 class project. It answers course questions, supports lab understanding, and helps draft project ideas using the local `slides/` and `lab/` materials.

## Core features

- local vector retrieval over course materials
- LangGraph workflow orchestration
- OpenRouter-based LLM generation
- Streamlit demo UI
- multi-chat workflow with `New Chat` and chat switching
- local chat history persistence across app restarts
- `Rename Chat` and `Delete Chat` actions for conversation management
- `Clear All Chats` and `Export Chat` actions in the sidebar
- visible workflow progress and active-agent trace in the UI
- front-end upload flow for adding new materials into the knowledge base
- automated tests with `pytest`

## Quick start

```bash
cd course_ta_agent_mvp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Then set `OPENROUTER_API_KEY` in `.env` or in the Streamlit sidebar.

Supported knowledge-source files:

- `slides/*.pdf`
- `lab/**/*.py`
- `materials/**/*.pdf`
- `materials/**/*.md`
- `materials/**/*.txt`
- `materials/**/*.py`

## Documentation

- Teammate setup guide: `docs/TEAM_SETUP.md`
- Formal development documentation: `docs/PROJECT_DOCUMENTATION.md`

## Testing

```bash
source .venv/bin/activate
pytest
```

## Notes

- The first run builds `data/course_index.json`.
- The app falls back to local template answers if the OpenRouter call fails.
- The virtual environment is machine-specific. Do not reuse the macOS `.venv` on Windows.
- Uploaded files are saved into `materials/` and indexed after rebuild.
- Chat history is stored locally in `data/chat_history.json` and restored when the app starts again.
- `New Chat` creates a separate thread while keeping earlier chats available in the sidebar.
- Broad questions such as course-wide exam review prompts do not automatically inherit the previous topic during retrieval.
