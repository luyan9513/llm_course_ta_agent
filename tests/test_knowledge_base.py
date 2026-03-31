from course_ta_agent_mvp.knowledge_base import tokenize


def test_tokenize_expands_common_aliases() -> None:
    tokens = tokenize("Explain vector db and RAG")
    assert "vector" in tokens
    assert "database" in tokens
    assert "retrieval" in tokens


def test_search_prefers_slide_for_tutor_queries(kb) -> None:
    results = kb.search("What is RAG?", route="tutor")
    assert results
    assert results[0].source_type == "slide"
    assert "Slide-06" in results[0].citation


def test_search_prefers_lab_for_lab_queries(kb) -> None:
    results = kb.search("Explain tool calling in Lab8", route="lab_coach")
    assert results
    assert results[0].source_type == "lab"
    assert "Lab8-1-Single-Tool-Calling.py" in results[0].citation
