"""Simple RAG x2 — RAG pipeline using Ollama for embeddings and generation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import ollama

LLM_MODEL = "gpt-oss:latest"
EMBED_MODEL = "nomic-embed-text"
INPUT_TXT_DESCRIPTION = "Short sample document — one focused topic (~5 KB)"
INPUT10_TXT_DESCRIPTION = (
    "Longer sample document — 10 numbered sections with headings and sub-sections (~80 KB)"
)

DEFAULT_TOP_K = 6
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
EMBED_BATCH_SIZE = 16
RETRIEVAL_CANDIDATES = 30
RRF_K = 60
SEMANTIC_WEIGHT = 0.5
KEYWORD_WEIGHT = 0.5
CACHE_VERSION = "v1-section-hybrid"
CACHE_DIR = Path(__file__).parent / ".rag_cache"

_SECTION_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\s+(.+)$")
_CLAUSE_IN_QUERY = re.compile(r"\b\d+(?:\.\d+)+\b")
_PR_IN_QUERY = re.compile(r"\b(PR\s+\d+(?:\.\d+)+-\d+)\b", re.IGNORECASE)
_WORD_IN_QUERY = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")


@dataclass
class Chunk:
    text: str
    index: int
    section_id: str = ""
    section_title: str = ""
    use_case_id: str = ""


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    semantic_score: float = 0.0
    keyword_score: float = 0.0


class SimpleRAG:
    def __init__(
        self,
        document_path: str | Path,
        llm_model: str = LLM_MODEL,
        embed_model: str = EMBED_MODEL,
        cache_dir: str | Path = CACHE_DIR,
    ):
        self.document_path = Path(document_path)
        self.llm_model = llm_model
        self.embed_model = embed_model
        self.cache_dir = Path(cache_dir)
        self.chunks: list[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.indexed_from_cache = False

    def load_and_index(self) -> int:
        if self._try_load_cache():
            self.indexed_from_cache = True
            return len(self.chunks)

        text = self.document_path.read_text(encoding="utf-8")
        self.chunks = self._chunk_text(text)
        if not self.chunks:
            self.embeddings = None
            return 0

        vectors = self._embed_batch([chunk.text for chunk in self.chunks])
        self.embeddings = np.array(vectors, dtype=np.float32)
        self._save_cache()
        self.indexed_from_cache = False
        return len(self.chunks)

    def search(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        if not self.chunks or self.embeddings is None:
            raise ValueError("No document indexed. Call load_and_index() first.")
        return self._retrieve(question, top_k)

    def query(self, question: str, top_k: int = DEFAULT_TOP_K) -> tuple[str, list[SearchResult]]:
        results = self.search(question, top_k=top_k)
        context = "\n\n---\n\n".join(r.chunk.text for r in results)

        response = ollama.chat(
            model=self.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant. Answer using only the provided context. "
                        "Cite section numbers or labels from the context when they help the reader. "
                        "If the context is insufficient, say so clearly. Be accurate and concise."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}",
                },
            ],
        )
        answer = response["message"]["content"]
        return answer, results

    def _chunk_text(self, text: str) -> list[Chunk]:
        sections = self._split_into_sections(text)
        if not sections:
            return self._chunk_plain_text(text)

        chunks: list[Chunk] = []
        index = 0
        for section_id, section_title, body_lines, use_case_id in sections:
            body = "\n".join(line for line in body_lines if line.strip()).strip()
            header = f"[Section {section_id} — {section_title}]"
            full_text = f"{header}\n\n{body}".strip() if body else header

            for piece in self._split_long_text(full_text):
                chunks.append(
                    Chunk(
                        text=piece,
                        index=index,
                        section_id=section_id,
                        section_title=section_title,
                        use_case_id=use_case_id,
                    )
                )
                index += 1

        return chunks

    def _split_into_sections(
        self, text: str
    ) -> list[tuple[str, str, list[str], str]]:
        """Split line-oriented text with numbered section headings into clause sections."""
        sections: list[tuple[str, str, list[str], str]] = []
        current_id = ""
        current_title = ""
        current_body: list[str] = []
        current_use_case = ""

        def flush() -> None:
            nonlocal current_body
            if current_id:
                sections.append(
                    (current_id, current_title, current_body, current_use_case)
                )
            current_body = []

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if current_body and current_body[-1] != "":
                    current_body.append("")
                continue

            heading = _SECTION_HEADING.match(line)
            if heading and len(line) < 220:
                flush()
                current_id = heading.group(1)
                current_title = heading.group(2).strip()
                parts = current_id.split(".")
                current_use_case = ".".join(parts[:2]) if len(parts) >= 2 else current_id
                continue

            if current_id:
                current_body.append(line)

        flush()
        return sections

    def _chunk_plain_text(self, text: str) -> list[Chunk]:
        """Fallback for documents without numbered section headings."""
        normalized = re.sub(r"\s+", " ", text.strip())
        if not normalized:
            return []

        chunks: list[Chunk] = []
        start = 0
        index = 0
        while start < len(normalized):
            end = min(start + CHUNK_SIZE, len(normalized))
            if end < len(normalized):
                boundary = normalized.rfind(" ", start, end)
                if boundary > start:
                    end = boundary
            piece = normalized[start:end].strip()
            if piece:
                chunks.append(Chunk(text=piece, index=index))
                index += 1
            if end >= len(normalized):
                break
            start = max(end - CHUNK_OVERLAP, start + 1)
        return chunks

    def _split_long_text(self, text: str) -> list[str]:
        if len(text) <= CHUNK_SIZE:
            return [text]

        parts: list[str] = []
        paragraphs = text.split("\n\n")
        current = ""

        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= CHUNK_SIZE:
                current = candidate
                continue
            if current:
                parts.append(current)
            if len(paragraph) <= CHUNK_SIZE:
                current = paragraph
                continue
            start = 0
            while start < len(paragraph):
                end = min(start + CHUNK_SIZE, len(paragraph))
                if end < len(paragraph):
                    boundary = paragraph.rfind(" ", start, end)
                    if boundary > start:
                        end = boundary
                parts.append(paragraph[start:end].strip())
                if end >= len(paragraph):
                    break
                start = max(end - CHUNK_OVERLAP, start + 1)
            current = ""

        if current:
            parts.append(current)
        return parts

    def _retrieve(self, question: str, top_k: int) -> list[SearchResult]:
        query_vec = np.array(self._embed(question), dtype=np.float32)
        semantic = self._cosine_similarity(query_vec, self.embeddings)
        keyword = np.array([self._keyword_score(question, c) for c in self.chunks], dtype=np.float32)

        sem_order = np.argsort(semantic)[::-1][:RETRIEVAL_CANDIDATES]
        kw_order = np.argsort(keyword)[::-1][:RETRIEVAL_CANDIDATES]

        fused = np.zeros(len(self.chunks), dtype=np.float32)
        for rank, idx in enumerate(sem_order):
            fused[idx] += SEMANTIC_WEIGHT / (RRF_K + rank + 1)
        for rank, idx in enumerate(kw_order):
            fused[idx] += KEYWORD_WEIGHT / (RRF_K + rank + 1)

        query_clauses = _CLAUSE_IN_QUERY.findall(question)
        if query_clauses:
            best_clause = max(query_clauses, key=len)
            use_case = ".".join(best_clause.split(".")[:2]) if "." in best_clause else best_clause
            for i, chunk in enumerate(self.chunks):
                if chunk.section_id == best_clause or chunk.section_id.startswith(f"{best_clause}."):
                    fused[i] += 0.2
                elif chunk.use_case_id == use_case or chunk.use_case_id.startswith(f"{use_case}."):
                    fused[i] += 0.1
                elif best_clause in chunk.text:
                    fused[i] += 0.05

        top_indices = np.argsort(fused)[::-1][:top_k]
        return [
            SearchResult(
                chunk=self.chunks[i],
                score=float(fused[i]),
                semantic_score=float(semantic[i]),
                keyword_score=float(keyword[i]),
            )
            for i in top_indices
        ]

    @staticmethod
    def _query_terms(question: str) -> list[str]:
        terms: list[str] = []
        terms.extend(_CLAUSE_IN_QUERY.findall(question))
        terms.extend(m.group(1) for m in _PR_IN_QUERY.finditer(question))
        terms.extend(m.group(0).lower() for m in _WORD_IN_QUERY.finditer(question))
        seen: set[str] = set()
        unique: list[str] = []
        for term in terms:
            key = term.lower()
            if key not in seen:
                seen.add(key)
                unique.append(term)
        return unique

    def _keyword_score(self, question: str, chunk: Chunk) -> float:
        terms = self._query_terms(question)
        if not terms:
            return 0.0

        haystack = chunk.text.lower()
        score = 0.0
        max_score = 0.0

        for term in terms:
            term_lower = term.lower()
            weight = 1.0
            if _CLAUSE_IN_QUERY.fullmatch(term):
                weight = 4.0
            elif term_lower.startswith("pr"):
                weight = 5.0
            max_score += weight

            if term_lower in haystack:
                score += weight
            if chunk.section_id == term or chunk.section_id.startswith(f"{term}."):
                score += weight * 1.5
            if chunk.use_case_id and (
                chunk.use_case_id == term or chunk.use_case_id.startswith(f"{term}.")
            ):
                score += weight

        return score / max_score if max_score else 0.0

    def _embed(self, text: str) -> list[float]:
        response = ollama.embed(model=self.embed_model, input=text)
        return response["embeddings"][0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            response = ollama.embed(model=self.embed_model, input=batch)
            vectors.extend(response["embeddings"])
        return vectors

    def _cache_key(self) -> str:
        stat = self.document_path.stat()
        payload = (
            f"{CACHE_VERSION}|{self.document_path.resolve()}|{stat.st_mtime_ns}|"
            f"{stat.st_size}|{self.embed_model}|{CHUNK_SIZE}|{CHUNK_OVERLAP}"
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def _cache_file(self) -> Path:
        return self.cache_dir / f"{self._cache_key()}.npz"

    def _try_load_cache(self) -> bool:
        cache_file = self._cache_file()
        if not cache_file.is_file():
            return False

        data = np.load(cache_file, allow_pickle=True)
        texts = data["texts"].tolist()
        section_ids = data["section_ids"].tolist() if "section_ids" in data else [""] * len(texts)
        section_titles = (
            data["section_titles"].tolist() if "section_titles" in data else [""] * len(texts)
        )
        use_case_ids = data["use_case_ids"].tolist() if "use_case_ids" in data else [""] * len(texts)
        self.chunks = [
            Chunk(
                text=text,
                index=i,
                section_id=section_ids[i],
                section_title=section_titles[i],
                use_case_id=use_case_ids[i],
            )
            for i, text in enumerate(texts)
        ]
        self.embeddings = data["embeddings"].astype(np.float32)
        return True

    def _save_cache(self) -> None:
        if self.embeddings is None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            self._cache_file(),
            embeddings=self.embeddings,
            texts=np.array([c.text for c in self.chunks], dtype=object),
            section_ids=np.array([c.section_id for c in self.chunks], dtype=object),
            section_titles=np.array([c.section_title for c in self.chunks], dtype=object),
            use_case_ids=np.array([c.use_case_id for c in self.chunks], dtype=object),
        )

    @staticmethod
    def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        query_norm = query / (np.linalg.norm(query) + 1e-10)
        matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
        return matrix_norm @ query_norm
