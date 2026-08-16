from pathlib import Path

from src.vector_store import (
    create_vector_store,
    load_vector_store,
    save_vector_store,
)


# ============================================================
# TEST FAISS SAVE AND LOAD
# ============================================================

def test_save_and_load_vector_store(tmp_path):

    texts = [
        "DStarix AI Assistant is an AI project.",
        "The project uses Gemini and LangChain.",
    ]

    # Create a temporary location for this test
    vectorstore_path = tmp_path / "vectorstore"

    # --------------------------------------------------------
    # STEP 1: Create FAISS
    # --------------------------------------------------------

    vector_store = create_vector_store(
        texts=texts,
        source="test.txt",
    )

    assert vector_store is not None

    # --------------------------------------------------------
    # STEP 2: Save FAISS
    # --------------------------------------------------------

    save_vector_store(
        vector_store,
        str(vectorstore_path),
    )

    # --------------------------------------------------------
    # STEP 3: Check saved files
    # --------------------------------------------------------

    assert (
        vectorstore_path / "index.faiss"
    ).exists()

    assert (
        vectorstore_path / "index.pkl"
    ).exists()

    # --------------------------------------------------------
    # STEP 4: Load FAISS
    # --------------------------------------------------------

    loaded_vector_store = load_vector_store(
        str(vectorstore_path)
    )

    assert loaded_vector_store is not None

    # --------------------------------------------------------
    # STEP 5: Check number of stored vectors
    # --------------------------------------------------------

    assert (
        loaded_vector_store.index.ntotal == 2
    )