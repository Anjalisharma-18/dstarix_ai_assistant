from src.document_processor import (
    clean_text,
    split_text_into_chunks,
)


# ============================================================
# TEST 1 — TEXT CLEANING
# ============================================================

def test_clean_text():

    text = "Hello    world.\n\n\nThis   is a test."

    cleaned = clean_text(text)

    assert cleaned == "Hello world.\n\nThis is a test."


# ============================================================
# TEST 2 — CHUNKING
# ============================================================

def test_split_text_into_chunks():

    text = "This is a test document. " * 100

    chunks = split_text_into_chunks(
        text,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk) <= 100