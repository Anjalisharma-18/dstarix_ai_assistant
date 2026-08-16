from langchain_core.documents import Document

from src.rag_chain import format_sources


# ============================================================
# TEST 1 — SOURCE WITHOUT PAGE NUMBER
# ============================================================

def test_source_without_page():

    documents = [
        Document(
            page_content=(
                "The internship duration is three months."
            ),
            metadata={
                "source": "internship_guide.txt",
                "chunk_index": 2,
            },
        )
    ]

    sources = format_sources(documents)

    assert len(sources) == 1

    assert sources[0]["source"] == (
        "internship_guide.txt"
    )

    assert sources[0]["page"] is None

    assert sources[0]["chunk_index"] == 2


# ============================================================
# TEST 2 — SOURCE WITH PAGE NUMBER
# ============================================================

def test_source_with_page():

    documents = [
        Document(
            page_content=(
                "The internship duration is three months."
            ),
            metadata={
                "source": "internship_guide.pdf",
                "page": 4,
                "chunk_index": 8,
            },
        )
    ]

    sources = format_sources(documents)

    assert len(sources) == 1

    assert sources[0]["source"] == (
        "internship_guide.pdf"
    )

    assert sources[0]["page"] == 4

    assert sources[0]["chunk_index"] == 8


# ============================================================
# TEST 3 — MULTIPLE SOURCES
# ============================================================

def test_multiple_sources():

    documents = [
        Document(
            page_content=(
                "Internship duration is three months."
            ),
            metadata={
                "source": "internship_guide.pdf",
                "page": 4,
                "chunk_index": 1,
            },
        ),
        Document(
            page_content=(
                "Weekly tasks are assigned."
            ),
            metadata={
                "source": "task_guide.pdf",
                "page": 7,
                "chunk_index": 3,
            },
        ),
    ]

    sources = format_sources(documents)

    assert len(sources) == 2

    assert sources[0]["source"] == (
        "internship_guide.pdf"
    )

    assert sources[0]["page"] == 4

    assert sources[1]["source"] == (
        "task_guide.pdf"
    )

    assert sources[1]["page"] == 7


# ============================================================
# TEST 4 — EMPTY DOCUMENT LIST
# ============================================================

def test_empty_sources():

    sources = format_sources([])

    assert sources == []