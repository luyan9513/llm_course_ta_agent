# Team Setup Guide

This guide is for teammates who want to run the project locally and contribute code.

## What this project is

`CourseTA Agent` is a course-grounded LLM agent for the IS6620 class.

It supports three user-facing roles:

- `Tutor`
- `Lab Coach`
- `Project Advisor`

Internally, the app uses:

- local vector retrieval based on TF-IDF
- a LangGraph workflow
- OpenRouter for model inference
- Streamlit for the demo UI
- multi-chat session management in the sidebar
- local chat persistence in `data/chat_history.json`
- visible workflow progress for routing, retrieval, generation, review, and finalization
- a `materials/` folder for user-added knowledge sources

## Folder overview

```text
course_ta_agent_mvp/
├── app.py
├── requirements.txt
├── pytest.ini
├── .env.example
├── slides/
├── lab/
├── data/
├── tests/
├── docs/
└── course_ta_agent_mvp/
    ├── config.py
    ├── knowledge_base.py
    ├── llm.py
    └── workflow.py
```

## Python version

Recommended:

- Python 3.11 or Python 3.12

Do not reuse another teammate's `.venv`.

Each person must create a fresh local virtual environment.

## macOS setup

```bash
cd /path/to/course_ta_agent_mvp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Windows setup

### PowerShell

```powershell
cd C:\path\to\course_ta_agent_mvp
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

If activation is blocked:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Command Prompt

```bat
cd C:\path\to\course_ta_agent_mvp
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

## OpenRouter configuration

You can configure the model in either:

- `.env`
- the Streamlit sidebar

Required:

- `OPENROUTER_API_KEY`

Recommended starter model:

- `openai/gpt-4o-mini`

## Running tests

```bash
source .venv/bin/activate
pytest
```

The tests do not call OpenRouter. They use local fixtures and monkeypatching.

## Rebuilding the knowledge base

The app builds a cached course index in `data/course_index.json`.

Rebuild it when:

- slide PDFs change
- lab files change
- uploaded material files change
- retrieval logic changes

You can rebuild it from the UI with the sidebar button.

## Chat behavior

The app supports multiple chats inside one running Streamlit session.

- `New Chat` starts a separate conversation thread
- older chats remain visible in the sidebar
- selecting an older chat restores its message history
- each chat keeps its own short-term memory context
- chats are restored after the app restarts
- `Rename Chat` changes the active chat title
- `Delete Chat` removes the active chat and switches to another one
- `Clear All Chats` resets the local chat store to one fresh conversation
- `Export Chat` downloads the active conversation as a Markdown transcript

Current limitation:

- chat history is stored locally for one machine and is not yet synced across devices

## Adding new materials from the UI

The sidebar includes:

- `Upload Additional Materials`
- `Add Files to Knowledge Base`

Supported upload file types:

- `pdf`
- `md`
- `txt`
- `py`

Uploaded files are saved into the local `materials/` folder.

## Workflow progress in the UI

When the user submits a question, the assistant now shows a live workflow status panel.

The panel reports the current stage:

- routing
- retrieval
- generation
- review
- finalization

This is useful both for debugging and for classroom demo purposes because users can see which part of the agent pipeline is active.

## Common issues

### SSL certificate error

Reinstall dependencies inside `.venv`:

```bash
python -m pip install -r requirements.txt
```

### OpenRouter privacy or provider restriction error

Check your OpenRouter account privacy and provider settings, then retry with a model that has available endpoints.

### App falls back to template answers

This usually means:

- the API key is missing
- the model name is invalid
- OpenRouter returned an error

Check the terminal output and the workflow trace in the UI.

## Contribution notes

If you change retrieval logic, run:

```bash
pytest
```

If you change prompts or workflow logic, also run the Streamlit app manually and test:

- a concept question
- a lab question
- a project proposal question
- a broad course-wide question after a narrow topic question
