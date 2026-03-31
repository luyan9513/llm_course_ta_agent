from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import DEFAULT_HISTORY_LIMIT
from .knowledge_base import CourseKnowledgeBase, SearchResult, tokenize
from .llm import OpenRouterError, chat_completion


SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?;])\s+")
BROAD_QUERY_HINTS = {
    "entire course",
    "whole course",
    "overall course",
    "all topics",
    "everything",
    "comprehensive",
    "final exam",
    "midterm",
    "review sheet",
    "revision",
    "course summary",
    "full course",
}


def should_carry_history(query: str, history: list[dict[str, str]]) -> bool:
    if not history:
        return False

    lowered = query.lower()
    if any(hint in lowered for hint in BROAD_QUERY_HINTS):
        return False

    if any(token in lowered for token in {"entire", "whole", "overall", "all ", "everything"}):
        return False

    if len(lowered.split()) >= 10 and any(token in lowered for token in {"exam", "review", "summary"}):
        return False

    return True


def emit_progress(state: "AgentGraphState", stage: str, detail: str) -> None:
    callback = state.get("progress_callback")
    if callback:
        callback(stage, detail)


def route_query(query: str, history: list[dict[str, str]]) -> str:
    text = " ".join([item["content"] for item in history[-2:]] + [query]).lower()
    project_keywords = {
        "proposal",
        "project",
        "milestone",
        "dataset",
        "evaluation",
        "architecture",
        "capstone",
    }
    lab_keywords = {
        "lab",
        "debug",
        "code",
        "error",
        "streamlit",
        "script",
        "file",
        "function",
        "implementation",
        "tool calling",
    }

    if any(keyword in text for keyword in project_keywords):
        return "project_advisor"
    if any(keyword in text for keyword in lab_keywords):
        return "lab_coach"
    return "tutor"


def split_sentences(text: str) -> list[str]:
    lines = [line.strip() for line in SENTENCE_SPLIT_PATTERN.split(text) if line.strip()]
    return [line for line in lines if len(line) > 30]


def rank_sentences(query: str, results: list[SearchResult], limit: int = 5) -> list[tuple[str, str]]:
    query_tokens = set(tokenize(query))
    ranked: list[tuple[float, str, str]] = []

    for result in results:
        for sentence in split_sentences(result.text):
            sentence_tokens = set(tokenize(sentence))
            overlap = len(query_tokens.intersection(sentence_tokens))
            if overlap == 0:
                continue
            score = overlap + (result.score / 20.0)
            ranked.append((score, sentence, result.citation))

    ranked.sort(key=lambda item: item[0], reverse=True)
    unique: list[tuple[str, str]] = []
    seen = set()
    for _, sentence, citation in ranked:
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append((sentence, citation))
        if len(unique) >= limit:
            break

    return unique


def infer_course_topics(results: list[SearchResult]) -> list[str]:
    keywords = Counter()
    seed_terms = {
        "prompt",
        "prompting",
        "memory",
        "streamlit",
        "retrieval",
        "rag",
        "chromadb",
        "tool",
        "calling",
        "agent",
        "langgraph",
        "evaluation",
        "reasoning",
        "dspy",
        "fine",
        "tuning",
    }
    for result in results:
        for token in tokenize(result.text):
            if token in seed_terms:
                keywords[token] += 1
    return [item for item, _ in keywords.most_common(6)]


def summarize_source_for_project(result: SearchResult) -> str:
    name = result.source_name.lower()
    if "lab6-4" in name:
        summary = "Streamlit chat interface and session-based interaction"
    elif "lab6-2" in name:
        summary = "short-term memory for multi-turn conversations"
    elif "lab7-1" in name or "lab7-2" in name or "lab7-3" in name:
        summary = "vector database and retrieval setup"
    elif "lab8-1" in name or "lab8-2" in name:
        summary = "tool calling and parallel tool execution"
    elif "lab9_2" in name:
        summary = "multi-agent state-machine workflow"
    elif "lab9_3" in name or "lab9_4" in name:
        summary = "human-in-the-loop and LangGraph orchestration"
    elif "slide-07" in name:
        summary = "RAG concepts and retrieval workflow"
    elif "slide-08" in name:
        summary = "tool calling concepts"
    elif "slide-09" in name:
        summary = "agentic AI and agent architectures"
    else:
        summary = "course material relevant to the proposed system"
    return f"- `{result.citation}`: {summary}"


def format_sources(results: list[SearchResult]) -> str:
    lines = []
    seen = set()
    for result in results:
        source_line = f"- `{result.citation}`"
        if source_line in seen:
            continue
        seen.add(source_line)
        lines.append(source_line)
    return "\n".join(lines[:6])


def extract_json_block(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    candidates = [stripped]
    if "```json" in stripped:
        candidates.append(stripped.split("```json", 1)[1].split("```", 1)[0].strip())
    elif "```" in stripped:
        candidates.append(stripped.split("```", 1)[1].split("```", 1)[0].strip())

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def normalize_response_payload(payload: dict[str, Any], fallback_sources: list[str]) -> dict[str, Any]:
    title = str(payload.get("title", "")).strip()
    summary = str(payload.get("summary", "")).strip()
    sections = payload.get("sections", [])
    normalized_sections: list[dict[str, Any]] = []
    if isinstance(sections, list):
        for section in sections:
            if not isinstance(section, dict):
                continue
            heading = str(section.get("heading", "")).strip()
            items = [str(item).strip() for item in section.get("items", []) if str(item).strip()]
            if heading or items:
                normalized_sections.append({"heading": heading, "items": items})

    table = payload.get("table")
    normalized_table = None
    if isinstance(table, dict):
        columns = [str(column).strip() for column in table.get("columns", []) if str(column).strip()]
        rows = table.get("rows", [])
        normalized_rows: list[list[str]] = []
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, list):
                    normalized_rows.append([str(cell).strip() for cell in row])
        if columns and normalized_rows:
            normalized_table = {
                "title": str(table.get("title", "")).strip(),
                "columns": columns,
                "rows": normalized_rows,
            }

    sources = payload.get("sources", [])
    normalized_sources = [str(source).strip() for source in sources if str(source).strip()]
    if not normalized_sources:
        normalized_sources = fallback_sources

    return {
        "title": title,
        "summary": summary,
        "sections": normalized_sections,
        "table": normalized_table,
        "sources": normalized_sources,
    }


def payload_to_markdown(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    if payload.get("title"):
        parts.append(f"## {payload['title']}")
    if payload.get("summary"):
        parts.append(payload["summary"])
    for section in payload.get("sections", []):
        heading = section.get("heading", "").strip()
        if heading:
            parts.append(f"**{heading}**")
        items = section.get("items", [])
        if items:
            parts.append("\n".join(f"- {item}" for item in items))
    table = payload.get("table")
    if table:
        table_title = table.get("title", "").strip()
        if table_title:
            parts.append(f"**{table_title}**")
        columns = table["columns"]
        row_lines = []
        for row in table["rows"]:
            entries = [f"{column}: {row[index] if index < len(row) else ''}" for index, column in enumerate(columns)]
            row_lines.append("- " + " | ".join(entries))
        parts.append("\n".join(row_lines))
    sources = payload.get("sources", [])
    if sources:
        parts.append("**Sources**")
        parts.append("\n".join(f"- `{source}`" for source in sources))
    return "\n\n".join(part for part in parts if part.strip())


def build_tutor_answer(query: str, results: list[SearchResult]) -> str:
    evidence = rank_sentences(query, results, limit=4)
    if not evidence:
        return (
            "I could not find enough grounded material for that question in the current course index.\n\n"
            "Try asking with a course keyword such as `RAG`, `memory`, `LangGraph`, `tool calling`, or a specific `Lab` number."
        )

    overview = evidence[0][0]
    bullets = "\n".join(f"- {sentence} [{citation}]" for sentence, citation in evidence)
    return (
        f"**Tutor Answer**\n"
        f"The closest grounded explanation in the course materials is: {overview} [{evidence[0][1]}]\n\n"
        f"**Key points from the course content**\n"
        f"{bullets}\n\n"
        f"**How to continue**\n"
        f"- Ask for a comparison question, for example `RAG vs fine-tuning`.\n"
        f"- Ask me to turn this into a study note or quiz.\n\n"
        f"**Sources**\n{format_sources(results)}"
    )


def build_context_block(results: list[SearchResult], max_items: int = 5) -> str:
    blocks = []
    for result in results[:max_items]:
        blocks.append(f"[{result.citation}]\n{result.text[:1600]}")
    return "\n\n".join(blocks)


def build_system_prompt(route: str) -> str:
    common = (
        "You are CourseTA Agent for an LLM course. Answer using only the provided course context. "
        "If the context is insufficient, say so clearly instead of inventing facts. "
        "Cite sources inline using square brackets like [Slide-08.pdf p.5] or [lab/lab8/Lab8-2-Parallel-Tool-Calling.py]. "
        "Do not use Markdown tables directly in the final text output. "
        "Return valid JSON only."
    )
    if route == "lab_coach":
        return (
            common
            + " You are acting as a lab coach. Focus on implementation logic, debugging hints, and which lab files matter most. "
            + "Do not claim that code was executed unless the context explicitly says so."
        )
    if route == "project_advisor":
        return (
            common
            + " You are acting as a project advisor. Provide a concrete course-aligned project idea, scope, MVP, and evaluation plan. "
            + "Ground the proposal in the course techniques that appear in the retrieved materials."
        )
    return common + " You are acting as a tutor. Explain concepts clearly and tie them back to course materials."


def build_user_prompt(
    *,
    query: str,
    route: str,
    history: list[dict[str, str]],
    results: list[SearchResult],
) -> str:
    history_block = "\n".join(
        f"{item['role'].upper()}: {item['content']}" for item in history[-4:]
    ) or "No prior conversation."
    route_label = {
        "tutor": "Tutor",
        "lab_coach": "Lab Coach",
        "project_advisor": "Project Advisor",
    }[route]
    task_hint = {
        "tutor": "Answer the user's course question and explain the concept.",
        "lab_coach": "Explain the relevant lab implementation and give next debugging or coding steps.",
        "project_advisor": "Draft a course project response with title, objective, MVP, and evaluation.",
    }[route]
    return (
        f"Route: {route_label}\n"
        f"Task: {task_hint}\n\n"
        f"Conversation history:\n{history_block}\n\n"
        f"User question:\n{query}\n\n"
        f"Retrieved course context:\n{build_context_block(results)}\n\n"
        f"Output requirements:\n"
        f"- Ground every major claim in the retrieved context.\n"
        f"- If context is missing, say what is missing.\n"
        f"- Do not output Markdown tables.\n"
        f"- Return valid JSON with this schema:\n"
        f'  {{"title": "string", "summary": "string", "sections": [{{"heading": "string", "items": ["string"]}}], "table": {{"title": "string", "columns": ["string"], "rows": [["string"]]}}, "sources": ["string"]}}\n'
        f"- Use `table` only when a compact tabular rendering is genuinely useful.\n"
        f"- Keep the response complete and concise.\n"
    )


def generate_answer_with_model(
    *,
    query: str,
    route: str,
    results: list[SearchResult],
    history: list[dict[str, str]],
    api_key: str | None,
    model: str | None,
) -> tuple[str, dict[str, Any] | None]:
    if not results:
        return (
            "I could not find enough grounded material for that question in the local course index.\n\n"
            "Try mentioning a slide topic, a lab number, or a more specific project theme.",
            None,
        )

    messages = [
        {"role": "system", "content": build_system_prompt(route)},
        {
            "role": "user",
            "content": build_user_prompt(
                query=query,
                route=route,
                history=history,
                results=results,
            ),
        },
    ]
    response = chat_completion(messages, api_key=api_key, model=model, max_tokens=1400)
    payload = extract_json_block(response["content"])
    fallback_sources = [result.citation for result in results[:6]]
    if payload is not None:
        normalized = normalize_response_payload(payload, fallback_sources)
        return payload_to_markdown(normalized), {"model": response["model"], "usage": response["usage"], "payload": normalized}

    fallback_answer = response["content"].strip()
    if "Sources" not in fallback_answer:
        fallback_answer += "\n\n**Sources**\n" + "\n".join(f"- `{source}`" for source in fallback_sources)
    return fallback_answer, {"model": response["model"], "usage": response["usage"], "payload": None}


def build_lab_answer(query: str, results: list[SearchResult]) -> str:
    evidence = rank_sentences(query, results, limit=4)
    labs = [result for result in results if result.source_type == "lab"]
    top_labs = []
    seen = set()
    for lab in labs:
        if lab.source_name in seen:
            continue
        seen.add(lab.source_name)
        top_labs.append(lab)
        if len(top_labs) >= 3:
            break

    lab_lines = "\n".join(
        f"- `{lab.source_name}`: matched because it overlaps with your question about `{query}`."
        for lab in top_labs
    )
    evidence_lines = "\n".join(f"- {sentence} [{citation}]" for sentence, citation in evidence)

    return (
        f"**Lab Coach Answer**\n"
        f"I routed this to the lab coach because your question looks implementation-oriented.\n\n"
        f"**Most relevant lab files**\n"
        f"{lab_lines or '- No specific lab file ranked highly enough; try mentioning a lab number.'}\n\n"
        f"**Grounded hints**\n"
        f"{evidence_lines or '- No strong sentence-level evidence found; inspect the matched lab files directly.'}\n\n"
        f"**Suggested next steps**\n"
        f"- Open the top matched lab file first and identify the main loop, model call, and state variables.\n"
        f"- If you are debugging, paste the error message in the next turn.\n"
        f"- If you are implementing a feature, ask for an MVP breakdown before coding.\n\n"
        f"**Sources**\n{format_sources(results)}"
    )


def build_project_answer(query: str, results: list[SearchResult]) -> str:
    topics = infer_course_topics(results)
    topic_line = ", ".join(topics[:5]) if topics else "memory, RAG, tool calling, and multi-agent workflow"
    selected_sources = []
    seen = set()
    preferred_results = sorted(results, key=lambda item: (item.source_type != "lab", -item.score))
    for result in preferred_results:
        key = result.citation
        if key in seen:
            continue
        seen.add(key)
        selected_sources.append(result)
        if len(selected_sources) >= 4:
            break

    evidence_lines = "\n".join(summarize_source_for_project(result) for result in selected_sources)
    sources = format_sources(results)

    return (
        f"**Project Advisor Draft**\n"
        f"**Title**\n"
        f"- CourseTA Agent: A Course-grounded assistant for IS6620 learning support\n\n"
        f"**Problem**\n"
        f"- Students need help connecting lecture concepts, labs, and project requirements.\n\n"
        f"**Proposed solution**\n"
        f"- Build a course-specific agent that answers questions, supports labs, and drafts project plans using course materials.\n\n"
        f"**MVP scope**\n"
        f"- Streamlit chat UI\n"
        f"- Retrieval over `slides` and `lab`\n"
        f"- Three routes: tutor, lab coach, project advisor\n"
        f"- Short-term chat memory\n"
        f"- Reviewer step before final proposal output\n\n"
        f"**Grounding from the course materials**\n"
        f"{evidence_lines or '- No sentence-level evidence found; ask with a more specific project theme.'}\n\n"
        f"**Course techniques to highlight**\n"
        f"- {topic_line}\n\n"
        f"**Evaluation idea**\n"
        f"- Test whether answers cite the correct lab or slide.\n"
        f"- Compare project suggestions against the course scope.\n"
        f"- Run demo scenarios for concept explanation, lab help, and proposal generation.\n\n"
        f"**Why this fits your request**\n"
        f"- Your prompt was: `{query}`.\n"
        f"- The current draft is grounded in the most relevant course materials, so it is easier to justify in class.\n\n"
        f"**Sources**\n{sources}"
    )


def review_answer(answer: str, results: list[SearchResult]) -> list[str]:
    notes = []
    citation_count = answer.count("[")
    source_list_count = answer.count("- `")
    if citation_count < 2 and source_list_count < 3:
        notes.append("Low grounding: fewer than two inline citations were included.")
    if len(results) < 3:
        notes.append("Low retrieval coverage: fewer than three chunks matched the query.")
    if "Sources" not in answer:
        notes.append("Missing source list.")
    return notes


class AgentGraphState(TypedDict, total=False):
    query: str
    history: list[dict[str, str]]
    api_key: str | None
    model: str | None
    kb: CourseKnowledgeBase
    route: str
    retrieval_query: str
    results: list[SearchResult]
    draft: str
    review_notes: list[str]
    answer: str
    llm_meta: dict[str, Any] | None
    response_payload: dict[str, Any] | None
    progress_callback: Callable[[str, str], None]
    history_used: bool


def _route_node(state: AgentGraphState) -> AgentGraphState:
    truncated_history = state.get("history", [])[-DEFAULT_HISTORY_LIMIT:]
    query = state["query"]
    history_used = should_carry_history(query, truncated_history)
    history_for_retrieval = truncated_history if history_used else []
    route = route_query(query, truncated_history)
    retrieval_query = " ".join([item["content"] for item in history_for_retrieval[-2:]] + [query])
    if route == "project_advisor":
        retrieval_query += " project agent streamlit memory chromadb rag retrieval tool calling langgraph"
    elif route == "lab_coach":
        retrieval_query += " lab implementation code walkthrough"
    emit_progress(state, "route", f"Selected `{route}` agent.")
    return {
        "history": history_for_retrieval,
        "history_used": history_used,
        "route": route,
        "retrieval_query": retrieval_query,
    }


def _retrieve_node(state: AgentGraphState) -> AgentGraphState:
    kb = state["kb"]
    emit_progress(state, "retrieve", "Searching the course knowledge base.")
    results = kb.search(state["retrieval_query"], route=state["route"])
    return {"results": results}


def _generate_node(state: AgentGraphState) -> AgentGraphState:
    query = state["query"]
    route = state["route"]
    results = state.get("results", [])
    history = state.get("history", [])
    api_key = state.get("api_key")
    model = state.get("model")

    llm_meta = None
    emit_progress(state, "generate", f"Generating response with `{route}` agent.")
    try:
        draft, llm_meta = generate_answer_with_model(
            query=query,
            route=route,
            results=results,
            history=history,
            api_key=api_key,
            model=model,
        )
    except OpenRouterError as exc:
        if route == "project_advisor":
            draft = build_project_answer(query, results)
        elif route == "lab_coach":
            draft = build_lab_answer(query, results)
        else:
            draft = build_tutor_answer(query, results)
        draft += f"\n\n**Model Fallback Notice**\n- {exc}"
    response_payload = llm_meta.get("payload") if llm_meta else None
    return {"draft": draft, "llm_meta": llm_meta, "response_payload": response_payload}


def _review_node(state: AgentGraphState) -> AgentGraphState:
    emit_progress(state, "review", "Running lightweight review checks.")
    review_notes = review_answer(state["draft"], state.get("results", []))
    return {"review_notes": review_notes}


def _finalize_node(state: AgentGraphState) -> AgentGraphState:
    emit_progress(state, "finalize", "Preparing final answer.")
    answer = state["draft"]
    review_notes = state.get("review_notes", [])
    if review_notes:
        answer += "\n\n**Reviewer Notes**\n" + "\n".join(f"- {note}" for note in review_notes)
    return {"answer": answer}


def build_workflow_app():
    graph = StateGraph(AgentGraphState)
    graph.add_node("route", _route_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("generate", _generate_node)
    graph.add_node("review", _review_node)
    graph.add_node("finalize", _finalize_node)
    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "review")
    graph.add_edge("review", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


WORKFLOW_APP = build_workflow_app()


def run_workflow(
    query: str,
    kb: CourseKnowledgeBase,
    history: list[dict[str, str]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    final_state = WORKFLOW_APP.invoke(
        {
            "query": query,
            "history": history,
            "api_key": api_key,
            "model": model,
            "kb": kb,
            "progress_callback": progress_callback,
        }
    )

    return {
        "route": final_state["route"],
        "results": final_state.get("results", []),
        "review_notes": final_state.get("review_notes", []),
        "answer": final_state["answer"],
        "llm_meta": final_state.get("llm_meta"),
        "response_payload": final_state.get("response_payload"),
        "history_used": final_state.get("history_used", False),
    }
