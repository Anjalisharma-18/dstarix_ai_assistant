from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import GEMINI_API_KEY


# ============================================================
# EMBEDDING MODEL CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "models/gemini-embedding-001"


# ============================================================
# CREATE EMBEDDING MODEL
# ============================================================

def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Create and return the Gemini embedding model.

    The model converts text into numerical vectors that can
    later be stored in FAISS for semantic search.
    """

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not configured. "
            "Please check your .env file."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )

    return embeddings


# ============================================================
# BACKWARD COMPATIBILITY
# ============================================================

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """
    Alias used by older project files.
    """

    return get_embedding_model()


# ============================================================
# CREATE EMBEDDING FOR ONE TEXT
# ============================================================

def create_embedding(text: str) -> list[float]:
    """
    Convert one piece of text into an embedding vector.
    """

    if not text or not text.strip():
        raise ValueError(
            "Cannot create an embedding from empty text."
        )

    embedding_model = get_embedding_model()

    vector = embedding_model.embed_query(text)

    return vector


# ============================================================
# CREATE EMBEDDINGS FOR MULTIPLE DOCUMENT CHUNKS
# ============================================================

def create_document_embeddings(
    texts: list[str],
) -> list[list[float]]:
    """
    Convert multiple document chunks into embedding vectors.
    """

    if not texts:
        raise ValueError(
            "No texts were provided for embedding."
        )

    cleaned_texts = [
        text.strip()
        for text in texts
        if text and text.strip()
    ]

    if not cleaned_texts:
        raise ValueError(
            "All provided texts are empty."
        )

    embedding_model = get_embedding_model()

    vectors = embedding_model.embed_documents(
        cleaned_texts
    )

    return vectors