from src.retriever import (
    create_retriever,
    retrieve_documents,
)


# ============================================================
# TEST 1 — CREATE RETRIEVER
# ============================================================

def test_create_retriever():

    texts = [
        "The DStarix internship duration is three months.",
        "The internship includes weekly tasks.",
        "The project uses Python and Generative AI.",
        "Students submit their work through GitHub.",
    ]

    retriever = create_retriever(
        texts=texts,
        source="internship_guide.txt",
        k=2,
    )

    assert retriever is not None


# ============================================================
# TEST 2 — RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def test_retrieve_documents():

    texts = [
        "The DStarix internship duration is three months.",
        "The internship includes weekly tasks.",
        "The project uses Python and Generative AI.",
        "Students submit their work through GitHub.",
    ]

    retriever = create_retriever(
        texts=texts,
        source="internship_guide.txt",
        k=2,
    )

    documents = retrieve_documents(
        retriever=retriever,
        question="How long is the internship?",
    )

    assert documents is not None

    assert len(documents) == 2

    # At least one retrieved document should contain
    # information related to the internship duration.
    retrieved_text = " ".join(
        document.page_content.lower()
        for document in documents
    )

    assert (
        "three months" in retrieved_text
        or "internship" in retrieved_text
    )


# ============================================================
# TEST 3 — EMPTY QUESTION SHOULD FAIL
# ============================================================

def test_empty_question():

    texts = [
        "The DStarix internship duration is three months.",
    ]

    retriever = create_retriever(
        texts=texts,
        source="test.txt",
        k=1,
    )

    try:
        retrieve_documents(
            retriever=retriever,
            question="",
        )

        assert False, (
            "Empty question should raise ValueError."
        )

    except ValueError:
        assert True