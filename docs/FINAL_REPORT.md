# CourseTA Agent

## Final Project Report

## 1. Introduction

### 1.1 Project idea

Our project, `CourseTA Agent`, is a course-specific LLM agent designed for the IS6620 large language model course. Instead of behaving like a general chatbot, the system is grounded on course materials and focuses on three practical student tasks:

- explaining course concepts
- helping students understand lab implementations
- supporting project ideation and proposal drafting

The main motivation is that students often struggle to connect lecture slides, lab code, and project requirements. Generic LLM answers are often too broad, insufficiently grounded, or disconnected from the actual teaching materials. We therefore built a lightweight agent system that retrieves relevant course content first and then generates role-specific answers using an LLM.

### 1.2 Key components of the solution

The solution has five main components:

- `Streamlit user interface`
  - provides the chat interface, chat management, workflow status display, and file upload
- `Course knowledge base`
  - reads local course materials from `slides/`, `lab/`, and `materials/`
- `RAG pipeline`
  - retrieves grounded course context before generation
- `LangGraph workflow`
  - routes each query through an explicit multi-step agent process
- `OpenRouter LLM layer`
  - generates the final answer using the retrieved course context

### 1.3 Main findings and deliverables

The project produced a runnable course-grounded agent system with the following deliverables:

- a working Streamlit application
- a local retrieval pipeline over course materials
- a LangGraph-based workflow with route, retrieve, generate, review, and finalize steps
- a multi-chat interface with chat persistence across app restarts
- a material upload feature for extending the knowledge base
- automated tests for retrieval and workflow behavior
- formal documentation for teammates and project presentation

The main finding from the implementation is that a lightweight and course-specific RAG agent can provide more relevant and explainable answers for a class project setting than a generic LLM chat interface.

## 2. Methodology

### 2.1 Problem framing

The business problem in our project can be interpreted as an educational support problem: students need fast and grounded assistance when reviewing course concepts, reading lab code, and planning their own final projects. The system therefore needs to satisfy three requirements:

- stay grounded in actual course materials
- adapt its answer style to different question types
- remain simple and reproducible enough for student laptops and team collaboration

### 2.2 Overall system design

The system follows a retrieval-augmented agent workflow:

1. the user submits a question through the Streamlit interface
2. the workflow classifies the question into one of three roles: `Tutor`, `Lab Coach`, or `Project Advisor`
3. the retriever searches the local course materials for relevant chunks
4. the LLM receives the user question, selected history, and retrieved context
5. a lightweight review step checks grounding and answer completeness
6. the final answer is rendered in the interface together with workflow trace and retrieved evidence

This design allows us to combine RAG with role-specific generation instead of treating all questions as one uniform chat task.

### 2.3 User interface and interaction design

The user interface is implemented with Streamlit in `app.py`. It provides:

- a chat interface for asking course questions
- a visible workflow progress panel
- multiple chats with `New Chat`, `Rename Chat`, `Delete Chat`, `Clear All Chats`, and `Export Chat`
- local chat restoration after app restart
- an upload interface for adding new materials to the knowledge base

The progress panel improves transparency because users can see when the system is routing, retrieving, generating, reviewing, and finalizing a response. This also strengthens the project demonstration because it makes the agent workflow visible.

### 2.4 Retrieval-augmented generation design

The RAG component is implemented in `course_ta_agent_mvp/knowledge_base.py`.

The retrieval process works as follows:

- parse local course materials from `slides/`, `lab/`, and `materials/`
- split documents into text chunks
- represent chunks using TF-IDF vectors
- compute similarity between the user query and stored chunks
- apply route-aware scoring and lightweight diversity selection to reduce redundant context
- return the top relevant chunks as grounded context for the model

Although this version does not yet use learned embeddings or a dedicated vector database, it still qualifies as a retrieval-augmented pipeline because generation is conditioned on retrieved course context rather than relying only on the model’s pretrained knowledge.

### 2.5 Agent workflow design

The workflow is implemented with LangGraph in `course_ta_agent_mvp/workflow.py`. The graph contains five stages:

- `route`
  - determine whether the question belongs to `Tutor`, `Lab Coach`, or `Project Advisor`
- `retrieve`
  - search the local course index for relevant material
- `generate`
  - call the OpenRouter model with grounded context
- `review`
  - check whether the answer includes enough grounding and source support
- `finalize`
  - return the final response to the UI

This explicit graph structure is one of the main reasons the project can be described as an LLM agent rather than a simple one-step chatbot.

### 2.6 Memory and chat persistence

The system supports two forms of memory:

- `short-term conversational memory`
  - recent messages within the active chat help maintain multi-turn coherence
- `local chat persistence`
  - chat list, messages, and active chat are stored locally and restored after restart

We also added broad-query suppression logic. If the user shifts from a narrow topic to a course-wide question, the retriever avoids automatically carrying over the previous local context. This prevents answers from being biased by an earlier narrow topic.

### 2.7 Testing methodology

We used `pytest` for automated validation. The test suite covers:

- tokenization and query expansion behavior
- retrieval ranking behavior
- route selection behavior
- broad-query history suppression
- model fallback behavior
- structured JSON answer parsing
- chat persistence logic

The tests are lightweight and deterministic, so teammates can run them without calling the external model API.

### 2.8 Key challenges and mitigation strategies

The project faced four main challenges.

**Challenge 1: Keeping answers grounded**

LLM outputs can become generic or hallucinated if they are not tied to retrieved context.

Strategy:

- retrieve local course content before generation
- include source references in the answer
- add a lightweight review step

**Challenge 2: Handling multiple question types**

Concept explanation, lab help, and project advice require different answer styles.

Strategy:

- introduce route-based role selection
- use role-specific prompts for `Tutor`, `Lab Coach`, and `Project Advisor`

**Challenge 3: Context contamination across turns**

Multi-turn chat can accidentally bias later answers toward an earlier topic.

Strategy:

- use short-term memory selectively
- suppress history when the user asks a broad course-wide question

**Challenge 4: Team usability and reproducibility**

The system had to run on different student laptops and be understandable to teammates with limited prior LLM engineering experience.

Strategy:

- keep the architecture lightweight
- avoid unnecessary framework complexity
- provide teammate setup documentation
- maintain automated tests and local persistence

## 3. Results

### 3.1 Implemented system

The final system successfully supports three user-facing capabilities:

- `Tutor`
  - explains concepts such as RAG, tool calling, memory, and LangGraph
- `Lab Coach`
  - helps users identify relevant lab files and understand implementation logic
- `Project Advisor`
  - generates grounded project ideas and proposal-style responses

The UI now also supports:

- visible workflow stages
- chat history persistence
- uploadable learning materials
- chat export for review and sharing

### 3.2 Qualitative performance

From our testing and manual evaluation, the system performs best on:

- course concepts with explicit keywords in slides or labs
- lab-specific questions that mention a lab number or technique
- project ideas that can be grounded in several course materials

Compared with a plain chatbot, the project is more explainable because:

- it shows retrieved evidence
- it shows workflow trace
- it keeps the answer within the course scope

### 3.3 Engineering outcomes

The project also achieved several engineering deliverables beyond the core demo:

- stable local execution in a student environment
- multi-chat management
- local persistence using a chat storage module
- structured answer rendering in the UI
- ten automated tests covering core workflow and storage behavior

These results show that the system is not only a conceptual prototype but also a usable class project artifact.

## 4. Limitations and Future Work

The current project is intentionally lightweight and therefore has several limitations.

- retrieval uses TF-IDF instead of learned embedding models
- there is no dedicated vector database such as ChromaDB yet
- route selection is rule-based rather than learned
- the review step is heuristic rather than model-based
- chat persistence is local only and does not support multi-user cloud sync
- the knowledge base is still relatively small and course-specific

These limitations were accepted as practical tradeoffs for a student project, because our main priority was to build a stable and explainable system that could be demonstrated reliably.

Future work can improve the system in several directions:

- replace TF-IDF retrieval with dense embeddings
- add ChromaDB or another vector database
- improve route classification
- add human-in-the-loop approval for proposal generation
- support cloud-based user accounts and synchronized chat history
- extend evaluation with a larger benchmark question set

## 5. Work Allocation

The following work allocation is suggested for a seven-member team. The names can be replaced with the actual student names before submission.

### Member 1: Project integration and report lead

- coordinated the overall project scope and milestones
- integrated the main application flow
- consolidated the final report and presentation materials

### Member 2: Front-end and user experience

- implemented the Streamlit interface
- added workflow progress display
- added chat management actions and export features

### Member 3: Retrieval and knowledge base

- organized course materials from `slides/`, `lab/`, and `materials/`
- implemented document ingestion and chunking
- maintained the retrieval pipeline

### Member 4: Workflow and agent logic

- implemented the LangGraph workflow
- designed route logic for `Tutor`, `Lab Coach`, and `Project Advisor`
- improved multi-turn context handling

### Member 5: LLM integration and prompting

- integrated OpenRouter model calls
- refined prompts and response structure
- improved fallback behavior when model calls fail

### Member 6: Persistence and testing

- implemented chat persistence logic
- added automated tests for workflow and storage behavior
- validated local execution and reproducibility

### Member 7: Documentation and demo preparation

- prepared teammate setup documentation
- refined the formal project documentation
- prepared demo flow, slide structure, and Q&A readiness

## 6. Conclusion

CourseTA Agent demonstrates that a course-specific LLM agent can be built with a relatively lightweight engineering stack while still showing the key ideas of modern LLM applications:

- retrieval-augmented generation
- explicit workflow orchestration
- role-based agent behavior
- user-facing interaction design
- reproducible local execution

For the IS6620 course setting, the system achieves a practical balance between ambition and reliability. It is sufficiently complete to run, explain, present, and extend, while remaining simple enough for a student team to understand and defend during evaluation.
