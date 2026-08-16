from src.retriever import create_retriever
from src.rag_chain import generate_rag_answer


# ============================================================
# TEST 1 — ANSWER AVAILABLE IN DOCUMENT
# ============================================================

def test_rag_answer_from_document():

    texts = [
        "The DStarix internship duration is three months.",
        "Interns receive weekly tasks during the internship.",
        "The project uses Python and Generative AI.",
    ]

    retriever = create_retriever(
        texts=texts,
        source="internship_guide.txt",
        k=2,
    )

    result = generate_rag_answer(
        retriever=retriever,
        question="How long is the DStarix internship?",
    )

    assert result is not None

    assert result["answer"]

    print("\nRAG ANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    print(result["sources"])


# ============================================================
# TEST 2 — CHECK SOURCE INFORMATION
# ============================================================

def test_rag_returns_sources():

    texts = [
        "The DStarix internship duration is three months.",
        "Interns receive weekly tasks during the internship.",
    ]

    retriever = create_retriever(
        texts=texts,
        source="internship_guide.txt",
        k=2,
    )

    result = generate_rag_answer(
        retriever=retriever,
        question="What is the internship duration?",
    )

    assert "sources" in result

    assert len(result["sources"]) > 0

    assert (
        result["sources"][0]["source"]
        == "internship_guide.txt"
    )


# ============================================================
# TEST 3 — DOCUMENT DOES NOT CONTAIN THE INFORMATION
# ============================================================

def test_rag_unavailable_information():

    texts = [
        "The DStarix internship duration is three months.",
        "Interns receive weekly tasks.",
    ]

    retriever = create_retriever(
        texts=texts,
        source="internship_guide.txt",
        k=2,
    )

    result = generate_rag_answer(
        retriever=retriever,
        question="What is the company's office address?",
    )

    print("\nUNAVAILABLE QUESTION ANSWER:")
    print(result["answer"])

    assert result["answer"]