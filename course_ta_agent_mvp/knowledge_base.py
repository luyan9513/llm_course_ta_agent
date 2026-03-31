from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import CACHE_PATH, DEFAULT_TOP_K, LAB_ROOT, MATERIALS_ROOT, PROJECT_ROOT, SLIDES_ROOT


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "please",
    "show",
    "that",
    "the",
    "this",
    "to",
    "we",
    "what",
    "when",
    "with",
    "you",
    "your",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
QUERY_EXPANSIONS = {
    "rag": "retrieval augmented generation",
    "vector db": "vector database embeddings retrieval",
    "vectordb": "vector database embeddings retrieval",
    "function calling": "tool calling",
    "multi-agent": "multi agent agentic system",
    "agentic": "agent multi agent",
    "chat memory": "short term memory multi turn conversation",
    "fine-tuning": "fine tuning finetuning",
    "finetuning": "fine tuning",
    "cot": "chain of thought reasoning",
    "hitl": "human in the loop",
}


@dataclass
class SearchResult:
    chunk_id: str
    score: float
    text: str
    source_path: str
    source_name: str
    source_type: str
    citation: str


def expand_query_aliases(text: str) -> str:
    expanded_terms = []
    lowered = text.lower()
    for phrase, expansion in QUERY_EXPANSIONS.items():
        if phrase in text or phrase in lowered:
            expanded_terms.append(expansion)
    if not expanded_terms:
        return text
    return f"{text} {' '.join(expanded_terms)}"


def tokenize(text: str) -> list[str]:
    expanded_text = expand_query_aliases(text)
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(expanded_text)]
    return [token for token in tokens if token not in STOP_WORDS and len(token) > 1]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_code_chunks(text: str, max_chars: int = 1200) -> list[str]:
    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        stripped = line.rstrip()
        current.append(stripped)
        current_len += len(stripped) + 1
        if current_len >= max_chars and stripped == "":
            chunk = normalize_text("\n".join(current))
            if chunk:
                chunks.append(chunk)
            current = []
            current_len = 0

    if current:
        chunk = normalize_text("\n".join(current))
        if chunk:
            chunks.append(chunk)

    return chunks


def split_text_chunks(text: str, max_chars: int = 1400) -> list[str]:
    paragraphs = [normalize_text(part) for part in re.split(r"\n\s*\n", text) if normalize_text(part)]
    if not paragraphs:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        if current and current_len + len(paragraph) + 2 > max_chars:
            chunks.append(normalize_text("\n\n".join(current)))
            current = []
            current_len = 0
        current.append(paragraph)
        current_len += len(paragraph) + 2

    if current:
        chunks.append(normalize_text("\n\n".join(current)))

    return chunks


def extract_pdf_pages(path: Path) -> list[dict[str, Any]]:
    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if not text:
            continue
        pages.append(
            {
                "text": text,
                "page": page_number,
            }
        )

    return pages


def extract_python_chunks(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"text": chunk} for chunk in split_code_chunks(text)]


def extract_text_file_chunks(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"text": chunk} for chunk in split_text_chunks(text)]


def discover_sources() -> list[Path]:
    slide_files = sorted(SLIDES_ROOT.glob("*.pdf"))
    lab_files = sorted(LAB_ROOT.rglob("*.py"))
    material_files = sorted(
        path
        for path in MATERIALS_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".txt", ".py"}
    ) if MATERIALS_ROOT.exists() else []
    return slide_files + lab_files + material_files


def build_citation(source_path: Path, page_number: int | None = None) -> str:
    if page_number is not None:
        return f"{source_path.name} p.{page_number}"
    return str(source_path.relative_to(PROJECT_ROOT))


def build_index_payload() -> dict[str, Any]:
    chunks: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []

    for source_path in discover_sources():
        if source_path.is_relative_to(SLIDES_ROOT):
            source_type = "slide"
        elif source_path.is_relative_to(LAB_ROOT):
            source_type = "lab"
        else:
            source_type = "material"
        file_record = {
            "path": str(source_path),
            "mtime": source_path.stat().st_mtime,
            "source_type": source_type,
        }
        files.append(file_record)

        if source_path.suffix.lower() == ".pdf":
            raw_chunks = extract_pdf_pages(source_path)
        elif source_path.suffix.lower() == ".py":
            raw_chunks = extract_python_chunks(source_path)
        else:
            raw_chunks = extract_text_file_chunks(source_path)

        for index, raw_chunk in enumerate(raw_chunks, start=1):
            text = raw_chunk["text"]
            tokens = tokenize(text)
            if len(tokens) < 8:
                continue

            page_number = raw_chunk.get("page")
            citation = build_citation(source_path, page_number)
            chunks.append(
                {
                    "id": f"{source_path.name}-{index}",
                    "text": text,
                    "tokens": tokens,
                    "source_path": str(source_path),
                    "source_name": source_path.name,
                    "source_type": source_type,
                    "page_number": page_number,
                    "citation": citation,
                }
            )

    document_frequency: Counter[str] = Counter()
    for chunk in chunks:
        document_frequency.update(set(chunk["tokens"]))

    return {
        "files": files,
        "chunks": chunks,
        "document_frequency": dict(document_frequency),
    }


def is_cache_valid(cache_payload: dict[str, Any]) -> bool:
    cached_files = {item["path"]: item["mtime"] for item in cache_payload.get("files", [])}
    current_files = discover_sources()
    if len(cached_files) != len(current_files):
        return False

    for path in current_files:
        if cached_files.get(str(path)) != path.stat().st_mtime:
            return False

    return True


class CourseKnowledgeBase:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.chunks = payload["chunks"]
        self.document_frequency = payload["document_frequency"]
        self.total_chunks = max(1, len(self.chunks))
        self._documents = [self._build_chunk_document(chunk) for chunk in self.chunks]
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            min_df=1,
        )
        self._matrix = self._vectorizer.fit_transform(self._documents)

    def _build_chunk_document(self, chunk: dict[str, Any]) -> str:
        source_hint = f"{chunk['source_name']} {chunk['source_type']} {chunk['citation']}"
        return f"{source_hint}\n{expand_query_aliases(chunk['text'])}"

    @classmethod
    def load(cls, force_rebuild: bool = False) -> "CourseKnowledgeBase":
        if not force_rebuild and CACHE_PATH.exists():
            payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if is_cache_valid(payload):
                return cls(payload)

        payload = build_index_payload()
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return cls(payload)

    def stats(self) -> dict[str, int]:
        slide_chunks = sum(1 for chunk in self.chunks if chunk["source_type"] == "slide")
        lab_chunks = sum(1 for chunk in self.chunks if chunk["source_type"] == "lab")
        material_chunks = sum(1 for chunk in self.chunks if chunk["source_type"] == "material")
        return {
            "chunks": len(self.chunks),
            "slide_chunks": slide_chunks,
            "lab_chunks": lab_chunks,
            "material_chunks": material_chunks,
        }

    def _route_preference(self, route: str | None, source_type: str, citation: str) -> float:
        citation_lower = citation.lower()
        if route == "lab_coach" and source_type == "lab":
            return 0.08
        if route == "project_advisor":
            if "lab9_4" in citation_lower or "lab9_2" in citation_lower:
                return 0.14
            if "lab6-4" in citation_lower or "lab7-" in citation_lower:
                return 0.11
            if "slide-09" in citation_lower or "slide-07" in citation_lower:
                return 0.09
            if "lab9" in citation_lower:
                return 0.10
            if source_type == "lab":
                return 0.05
        if route == "tutor" and source_type == "slide":
            return 0.06
        return 0.0

    def _mmr_select(
        self,
        query_vector: Any,
        candidate_indices: list[int],
        base_scores: list[float],
        top_k: int,
        diversity_lambda: float = 0.72,
    ) -> list[int]:
        selected: list[int] = []
        remaining = list(candidate_indices)

        while remaining and len(selected) < top_k:
            best_index = None
            best_score = None
            for index in remaining:
                candidate_position = candidate_indices.index(index)
                relevance = base_scores[candidate_position]
                redundancy = 0.0
                if selected:
                    pairwise = cosine_similarity(self._matrix[index], self._matrix[selected]).flatten()
                    redundancy = float(pairwise.max())
                mmr_score = diversity_lambda * relevance - (1 - diversity_lambda) * redundancy
                if best_score is None or mmr_score > best_score:
                    best_score = mmr_score
                    best_index = index

            if best_index is None:
                break
            selected.append(best_index)
            remaining.remove(best_index)

        return selected

    def search(self, query: str, top_k: int = DEFAULT_TOP_K, route: str | None = None) -> list[SearchResult]:
        expanded_query = expand_query_aliases(query)
        query_tokens = tokenize(expanded_query)
        if not query_tokens or not self.chunks:
            return []

        query_vector = self._vectorizer.transform([expanded_query])
        similarities = cosine_similarity(query_vector, self._matrix).flatten()
        candidate_indices = [index for index, score in enumerate(similarities) if score > 0]
        if not candidate_indices:
            return []

        scored_candidates: list[tuple[int, float]] = []
        for index in candidate_indices:
            chunk = self.chunks[index]
            score = float(similarities[index])
            score += self._route_preference(route, chunk["source_type"], chunk["citation"])
            if expand_query_aliases(query).lower() in chunk["text"].lower():
                score += 0.12
            scored_candidates.append((index, score))

        scored_candidates.sort(key=lambda item: item[1], reverse=True)
        short_list = scored_candidates[: max(top_k * 3, 12)]
        shortlist_indices = [item[0] for item in short_list]
        shortlist_scores = [item[1] for item in short_list]
        selected_indices = self._mmr_select(query_vector, shortlist_indices, shortlist_scores, top_k)

        results: list[SearchResult] = []
        for index in selected_indices:
            chunk = self.chunks[index]
            base_score = next(score for candidate_index, score in short_list if candidate_index == index)
            results.append(
                SearchResult(
                    chunk_id=chunk["id"],
                    score=base_score,
                    text=chunk["text"],
                    source_path=chunk["source_path"],
                    source_name=chunk["source_name"],
                    source_type=chunk["source_type"],
                    citation=chunk["citation"],
                )
            )

        return results
