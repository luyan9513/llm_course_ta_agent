from course_ta_agent_mvp.llm import OpenRouterError
from course_ta_agent_mvp.workflow import run_workflow, should_carry_history


def test_workflow_routes_lab_question_to_lab_coach(kb, monkeypatch) -> None:
    monkeypatch.setattr(
        "course_ta_agent_mvp.workflow.chat_completion",
        lambda *args, **kwargs: {
            "content": "Lab answer\n\nSources\n- [lab/lab8/Lab8-1-Single-Tool-Calling.py]",
            "model": "test-model",
            "usage": {"total_tokens": 10},
        },
    )
    state = run_workflow("Explain tool calling in Lab8", kb, [], api_key="test-key", model="test-model")
    assert state["route"] == "lab_coach"
    assert state["llm_meta"]["model"] == "test-model"


def test_workflow_falls_back_when_model_call_fails(kb, monkeypatch) -> None:
    def raise_error(*args, **kwargs):
        raise OpenRouterError("Simulated failure")

    monkeypatch.setattr("course_ta_agent_mvp.workflow.chat_completion", raise_error)
    state = run_workflow("What is RAG?", kb, [], api_key="test-key", model="test-model")
    assert state["route"] == "tutor"
    assert "Model Fallback Notice" in state["answer"]
    assert state["llm_meta"] is None


def test_workflow_project_route_uses_project_advisor(kb, monkeypatch) -> None:
    monkeypatch.setattr(
        "course_ta_agent_mvp.workflow.chat_completion",
        lambda *args, **kwargs: {
            "content": "Project plan\n\nSources\n- [lab/lab9/Lab9_4_LangGraph.py]",
            "model": "test-model",
            "usage": {"total_tokens": 12},
        },
    )
    state = run_workflow(
        "Propose a realistic course project based on the labs",
        kb,
        [],
        api_key="test-key",
        model="test-model",
    )
    assert state["route"] == "project_advisor"
    assert "Project plan" in state["answer"]


def test_broad_query_does_not_carry_previous_topic_history() -> None:
    history = [{"role": "user", "content": "What is function calling?"}]
    query = "What are likely to be tested in the final exam for the entire course?"
    assert should_carry_history(query, history) is False


def test_workflow_returns_structured_payload_when_model_outputs_json(kb, monkeypatch) -> None:
    monkeypatch.setattr(
        "course_ta_agent_mvp.workflow.chat_completion",
        lambda *args, **kwargs: {
            "content": """
            {
              "title": "Function Calling",
              "summary": "A model can decide when to use a tool.",
              "sections": [
                {
                  "heading": "Key Points",
                  "items": [
                    "The model receives tool definitions.",
                    "The system executes the selected function."
                  ]
                }
              ],
              "table": {
                "title": "Workflow",
                "columns": ["Step", "Description"],
                "rows": [
                  ["1", "Provide tool schema"],
                  ["2", "Generate tool call"],
                  ["3", "Execute function"]
                ]
              },
              "sources": ["Slide-08.pdf p.5", "lab/lab8/Lab8-1-Single-Tool-Calling.py"]
            }
            """,
            "model": "test-model",
            "usage": {"total_tokens": 42},
        },
    )
    state = run_workflow("What is function calling?", kb, [], api_key="test-key", model="test-model")
    assert state["response_payload"] is not None
    assert state["response_payload"]["title"] == "Function Calling"
    assert state["response_payload"]["table"]["title"] == "Workflow"
