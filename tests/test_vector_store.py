from src.vector_store import (
    create_documents,
    create_vector_store,
)


# ============================================================
# TEST 1 — CREATE DOCUMENT OBJECTS
# ============================================================

def test_create_documents():

    texts = [
        "DStarix AI Assistant is an AI project.",
        "The project uses Gemini and LangChain.",
    ]

    documents = create_documents(
        texts=texts,
        source="test.txt",
    )

    assert len(documents) == 2

    assert documents[0].page_content == (
        "DStarix AI Assistant is an AI project."
    )

    assert documents[0].metadata["source"] == "test.txt"

    assert documents[0].metadata["chunk_index"] == 0


# ============================================================
# TEST 2 — CREATE FAISS VECTOR STORE
# ============================================================

def test_create_vector_store():

    texts = [
        "DStarix AI Assistant is an AI project.",
        "The project uses Gemini and LangChain.",
    ]

    vector_store = create_vector_store(
        texts=texts,
        source="test.txt",
    )

    assert vector_store is not None

    assert vector_store.index.ntotal == 2