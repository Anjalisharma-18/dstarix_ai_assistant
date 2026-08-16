from src.rag_chain import (
    format_documents,
    create_rag_prompt,
)


# ============================================================
# TEST 1 — FORMAT DOCUMENTS
# ============================================================

def test_format_documents():

    from langchain_core.documents import Document

    documents = [
        Document(
            page_content=(
                "The internship duration is three months."
            ),
            metadata={
                "source": "internship_guide.txt",
                "chunk_index": 0,
            },
        )
    ]

    context = format_documents(
        documents
    )

    assert "three months" in context

    assert "internship_guide.txt" in context

    assert "Chunk Index: 0" in context


# ============================================================
# TEST 2 — EMPTY DOCUMENTS
# ============================================================

def test_format_empty_documents():

    context = format_documents([])

    assert context == ""


# ============================================================
# TEST 3 — RAG PROMPT
# ============================================================

def test_rag_prompt():

    prompt = create_rag_prompt()

    messages = prompt.format_messages(
        context="The internship duration is three months.",
        question="How long is the internship?",
    )

    assert len(messages) == 2

    prompt_text = "\n".join(
        message.content
        for message in messages
    )

    assert "ONLY" in prompt_text

    assert "three months" in prompt_text

    assert "uploaded documents" in prompt_text