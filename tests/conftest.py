from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from course_ta_agent_mvp.knowledge_base import CourseKnowledgeBase, tokenize


def build_test_payload() -> dict:
    chunks = [
        {
            "id": "slide-rag",
            "text": "Retrieval-Augmented Generation uses retrieval, augmentation, and generation to answer with external context.",
            "tokens": tokenize(
                "Retrieval-Augmented Generation uses retrieval, augmentation, and generation to answer with external context."
            ),
            "source_path": "slides/Slide-06.pdf",
            "source_name": "Slide-06.pdf",
            "source_type": "slide",
            "page_number": 30,
            "citation": "Slide-06.pdf p.30",
        },
        {
            "id": "slide-tools",
            "text": "Tool calling gives the model a menu of functions it can use to solve problems.",
            "tokens": tokenize(
                "Tool calling gives the model a menu of functions it can use to solve problems."
            ),
            "source_path": "slides/Slide-08.pdf",
            "source_name": "Slide-08.pdf",
            "source_type": "slide",
            "page_number": 5,
            "citation": "Slide-08.pdf p.5",
        },
        {
            "id": "lab-tools",
            "text": "Lab8 uses a tool schema and executes the selected function after parsing the model response.",
            "tokens": tokenize(
                "Lab8 uses a tool schema and executes the selected function after parsing the model response."
            ),
            "source_path": "lab/lab8/Lab8-1-Single-Tool-Calling.py",
            "source_name": "Lab8-1-Single-Tool-Calling.py",
            "source_type": "lab",
            "page_number": None,
            "citation": "lab/lab8/Lab8-1-Single-Tool-Calling.py",
        },
        {
            "id": "lab-graph",
            "text": "LangGraph can orchestrate route, retrieval, generation, review, and finalization in a graph workflow.",
            "tokens": tokenize(
                "LangGraph can orchestrate route, retrieval, generation, review, and finalization in a graph workflow."
            ),
            "source_path": "lab/lab9/Lab9_4_LangGraph.py",
            "source_name": "Lab9_4_LangGraph.py",
            "source_type": "lab",
            "page_number": None,
            "citation": "lab/lab9/Lab9_4_LangGraph.py",
        },
    ]
    document_frequency = Counter()
    for chunk in chunks:
        document_frequency.update(set(chunk["tokens"]))
    return {
        "chunks": chunks,
        "document_frequency": dict(document_frequency),
    }


@pytest.fixture
def kb() -> CourseKnowledgeBase:
    return CourseKnowledgeBase(build_test_payload())
