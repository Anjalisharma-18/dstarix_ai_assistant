from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.embeddings import get_embedding_model


# ============================================================
# CREATE DOCUMENT OBJECTS
# ============================================================

def create_documents(
    texts: list[str],
    source: str = "unknown",
) -> list[Document]:
    """
    Convert text chunks into LangChain Document objects.
    """

    if not texts:
        raise ValueError(
            "No text chunks were provided."
        )

    documents = []

    for index, text in enumerate(texts):

        if not text or not text.strip():
            continue

        document = Document(
            page_content=text.strip(),
            metadata={
                "source": source,
                "chunk_index": index,
            },
        )

        documents.append(document)

    if not documents:
        raise ValueError(
            "No valid documents could be created."
        )

    return documents


# ============================================================
# CREATE FAISS VECTOR STORE
# ============================================================

def create_vector_store(
    texts: list[str],
    source: str = "unknown",
) -> FAISS:
    """
    Create a FAISS vector store from text chunks.
    """

    documents = create_documents(
        texts=texts,
        source=source,
    )

    embedding_model = get_embedding_model()

    vector_store = FAISS.from_documents(
        documents,
        embedding_model,
    )

    return vector_store


# ============================================================
# SAVE FAISS VECTOR STORE
# ============================================================

def save_vector_store(
    vector_store: FAISS,
    directory: str = "vectorstore",
) -> None:
    """
    Save the FAISS vector store to disk.
    """

    if vector_store is None:
        raise ValueError(
            "Vector store cannot be None."
        )

    path = Path(directory)

    # Create the directory if it doesn't exist
    path.mkdir(
        parents=True,
        exist_ok=True,
    )

    vector_store.save_local(
        str(path)
    )


# ============================================================
# LOAD FAISS VECTOR STORE
# ============================================================

def load_vector_store(
    directory: str = "vectorstore",
) -> FAISS:
    """
    Load an existing FAISS vector store from disk.
    """

    path = Path(directory)

    if not path.exists():
        raise FileNotFoundError(
            f"Vector store directory not found: {path}"
        )

    index_file = path / "index.faiss"
    metadata_file = path / "index.pkl"

    if not index_file.exists():
        raise FileNotFoundError(
            f"FAISS index file not found: {index_file}"
        )

    if not metadata_file.exists():
        raise FileNotFoundError(
            f"FAISS metadata file not found: {metadata_file}"
        )

    embedding_model = get_embedding_model()

    vector_store = FAISS.load_local(
        str(path),
        embedding_model,
        allow_dangerous_deserialization=True,
    )

    return vector_store