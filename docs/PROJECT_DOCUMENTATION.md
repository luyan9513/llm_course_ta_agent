# CourseTA Agent

## Formal Development Documentation

## 1. Project Summary

CourseTA Agent is a course-specific LLM agent developed for the IS6620 class project. The system is designed to answer course questions, support lab understanding, and help students draft project ideas using the actual course materials rather than generic web knowledge.

The current implementation is intentionally lightweight. It is built to be reliable, easy to run on student laptops, and simple enough to explain clearly in a project presentation.

## 2. Objectives

The project has four main objectives:

- provide grounded answers based on course slides and lab files
- demonstrate retrieval-augmented generation
- demonstrate agent workflow orchestration with LangGraph
- provide a usable Streamlit demo for classroom presentation

## 3. Scope

The current system supports three task categories:

- `Tutor`
  - concept explanation and course Q&A
- `Lab Coach`
  - implementation-focused lab guidance
- `Project Advisor`
  - project idea and proposal support

The system is not intended to be a general-purpose chatbot. It is intentionally scoped to the course materials contained in `slides/` and `lab/`.

## 4. System Architecture

The architecture has four main layers:

### 4.1 User Interface

- Streamlit application in `app.py`
- accepts a user query
- shows the final answer
- shows workflow progress while the pipeline is running
- shows workflow trace and retrieved evidence
- supports multiple chats in one session
- restores chat history from local storage on restart
- supports file upload into a local `materials/` folder

### 4.2 Retrieval Layer

- implemented in `course_ta_agent_mvp/knowledge_base.py`
- extracts text from slide PDFs using `pypdf`
- extracts text from lab Python files
- extracts text from uploaded material files in `materials/`
- chunks the source material
- converts chunks into TF-IDF vectors
- retrieves relevant chunks using cosine similarity
- applies lightweight MMR-style reranking to reduce redundant retrieval results

### 4.3 Agent Workflow Layer

- implemented in `course_ta_agent_mvp/workflow.py`
- compiled as a LangGraph state graph
- workflow steps:
  1. route
  2. retrieve
  3. generate
  4. review
  5. finalize

### 4.4 Model Layer

- implemented in `course_ta_agent_mvp/llm.py`
- sends prompts to OpenRouter using the chat completions API
- uses `certifi` for explicit SSL certificate handling
- falls back to local template answers if the model call fails

## 5. Why the project does not currently use ChromaDB

The current retrieval implementation uses local TF-IDF vectorization instead of an external vector database.

This was a deliberate engineering choice for the current project stage:

- the dataset is small
- setup complexity is lower
- the project remains easier to run on different student machines
- the system still demonstrates vector-based retrieval and grounded generation
- uploaded files can be incorporated without additional database setup

ChromaDB remains a valid future extension if the project needs:

- persistent vector collections
- larger data volume
- more advanced embedding workflows

## 6. LangGraph Workflow Design

The LangGraph workflow is intentionally simple and linear.

### Node 1: Route

Classifies the incoming question into one of:

- tutor
- lab_coach
- project_advisor

### Node 2: Retrieve

Builds a retrieval query using:

- the current user query
- short recent history only when the new question appears to continue the same topic
- route-specific query hints

Then retrieves the most relevant chunks from the local course index.

### Node 3: Generate

Builds a route-specific prompt and sends the grounded context to OpenRouter.

### Node 4: Review

Performs a lightweight review pass over the generated answer:

- checks whether citations exist
- checks whether enough retrieval evidence exists
- checks whether a source section is present

### Node 5: Finalize

Appends review notes when needed and returns the final answer to the UI.

## 7. Retrieval Strategy

The retrieval system was upgraded from simple lexical matching to vector-based retrieval.

Current strategy:

- build TF-IDF vectors for all chunks
- vectorize the user query
- compute cosine similarity
- add a small route-aware preference score
- apply MMR-style selection to reduce repeated or noisy chunks

This provides a good balance between:

- simplicity
- reproducibility
- speed
- demonstrable retrieval quality

## 8. Testing Strategy

The project includes automated tests with `pytest`.

Current tests cover:

- tokenization and query expansion
- retrieval ranking behavior
- route selection behavior
- broad-query history suppression
- model-call fallback behavior
- structured JSON response parsing
- project route execution

The tests are intentionally lightweight and deterministic. They do not require a live OpenRouter key.

## 9. Cross-Platform Compatibility

The project code is cross-platform.

It should run on:

- macOS
- Windows
- Linux

The virtual environment is not cross-platform.

Therefore:

- each teammate must create a local `.venv`
- the existing macOS `.venv` must not be copied to Windows

## 10. Current Limitations

The current version is suitable for a school project demo, but it has clear limitations:

- retrieval uses TF-IDF instead of learned embeddings
- routing is rule-based instead of learned classification
- review is heuristic rather than model-based
- no human-in-the-loop approval step yet
- chat history is persisted locally but not yet synced across devices or users

## 11. Planned Extensions

Potential next steps include:

- replacing TF-IDF retrieval with ChromaDB or another vector database
- adding explicit HITL approval for project proposal generation
- improving route classification
- adding evaluation datasets and scoring scripts
- improving prompt templates for more consistent output quality

## 12. How to Run

### Setup

```bash
cd course_ta_agent_mvp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

### Configure API

Set:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openai/gpt-4o-mini
```

### Start the app

```bash
streamlit run app.py
```

### Add new materials

Users can add new knowledge sources through the Streamlit sidebar upload flow.

Supported file types:

- PDF
- Markdown
- text
- Python

Uploaded files are stored in the `materials/` folder and become searchable after the knowledge base is rebuilt.

### Start a new conversation

The sidebar `New Chat` button creates a new conversation without deleting the earlier ones in the current session.

This design helps with learning scenarios such as:

- keeping one chat for lab debugging
- keeping another chat for exam review
- returning to an older topic without mixing contexts

Users can also:

- rename the active chat
- delete the active chat
- clear all local chats and start over
- export the active chat as a Markdown transcript
- close and reopen the app while keeping previous local chat history

### Run tests

```bash
pytest
```

## 13. Deliverables

The current project deliverables are:

- runnable Streamlit demo
- grounded retrieval pipeline over course materials
- LangGraph-based workflow
- automated tests
- team setup guide
- formal project documentation

## 14. Conclusion

CourseTA Agent is a practical course-specific LLM agent that demonstrates the key ideas required for the class project:

- retrieval-augmented generation
- workflow orchestration
- grounded reasoning over local materials
- reproducible local execution

The implementation is intentionally modest in complexity, but it is complete enough to run, present, and extend.
