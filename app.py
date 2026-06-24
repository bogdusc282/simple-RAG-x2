"""Streamlit UI for simple RAG x2."""

from pathlib import Path

import ollama
import streamlit as st

from rag import (
    DEFAULT_TOP_K,
    EMBED_MODEL,
    INPUT10_TXT_DESCRIPTION,
    INPUT_TXT_DESCRIPTION,
    LLM_MODEL,
    SimpleRAG,
)

PROJECT_DIR = Path(__file__).parent
AVAILABLE_DOCUMENTS = {
    "input10.txt": PROJECT_DIR / "input10.txt",
    "input.txt": PROJECT_DIR / "input.txt",
}
DOCUMENT_DESCRIPTIONS = {
    "input.txt": INPUT_TXT_DESCRIPTION,
    "input10.txt": INPUT10_TXT_DESCRIPTION,
}


@st.cache_resource
def get_rag(document_path: str) -> SimpleRAG:
    rag = SimpleRAG(document_path)
    rag.load_and_index()
    return rag


def check_ollama_models() -> list[str]:
    try:
        models = ollama.list()
        return [m["model"] for m in models.get("models", [])]
    except Exception:
        return []


def main() -> None:
    st.set_page_config(page_title="simple RAG x2", page_icon="📄", layout="centered")
    st.title("simple RAG x2")

    selected_document = st.selectbox(
        "Source document",
        options=list(AVAILABLE_DOCUMENTS.keys()),
    )
    document_path = AVAILABLE_DOCUMENTS[selected_document]

    st.caption(f"Document: `{document_path.name}` · LLM: `{LLM_MODEL}` · Embeddings: `{EMBED_MODEL}`")
    st.markdown(f"**About this file:** {DOCUMENT_DESCRIPTIONS[selected_document]}")

    available = check_ollama_models()
    missing = []
    for model in (LLM_MODEL, EMBED_MODEL):
        if not any(m == model or m.startswith(f"{model}:") for m in available):
            missing.append(model)

    if missing:
        st.error(
            "Missing Ollama models. Pull them first:\n\n"
            + "\n".join(f"`ollama pull {m}`" for m in missing)
        )
        st.stop()

    with st.spinner("Loading and indexing document..."):
        try:
            rag = get_rag(str(document_path))
        except Exception as exc:
            st.error(f"Failed to index document: {exc}")
            st.stop()

    cache_note = " (from cache)" if rag.indexed_from_cache else " (fresh index)"
    st.success(f"Indexed **{len(rag.chunks)}** sections from `{document_path.name}`{cache_note}")

    with st.expander("Preview source document"):
        st.text(document_path.read_text(encoding="utf-8")[:2000] + "...")

    placeholder = (
        "e.g. What are the pre-conditions for section 6.3?"
        if selected_document == "input10.txt"
        else "e.g. What are the pre-conditions for this topic?"
    )
    question = st.text_input("Ask a question about the document", placeholder=placeholder)

    top_k = st.slider("Number of context chunks", min_value=1, max_value=10, value=DEFAULT_TOP_K)

    if st.button("Ask", type="primary", disabled=not question.strip()):
        with st.spinner("Searching and generating answer..."):
            try:
                answer, results = rag.query(question.strip(), top_k=top_k)
            except Exception as exc:
                st.error(f"Query failed: {exc}")
                st.stop()

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved context")
        for i, result in enumerate(results, start=1):
            section = result.chunk.section_id or "—"
            st.markdown(
                f"**Chunk {i}** — `{section}` · "
                f"fused {result.score:.3f} · "
                f"semantic {result.semantic_score:.3f} · "
                f"keyword {result.keyword_score:.3f}"
            )
            st.text(result.chunk.text)


if __name__ == "__main__":
    main()
