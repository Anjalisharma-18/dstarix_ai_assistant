from src.embeddings import (
    create_embedding,
    create_document_embeddings,
)


def test_single_embedding():

    vector = create_embedding(
        "DStarix AI Assistant"
    )

    assert isinstance(vector, list)
    assert len(vector) > 0


def test_multiple_embeddings():

    texts = [
        "DStarix AI Assistant is an AI project.",
        "The project uses Gemini and LangChain.",
    ]

    vectors = create_document_embeddings(texts)

    assert isinstance(vectors, list)
    assert len(vectors) == 2
    assert len(vectors[0]) > 0
    assert len(vectors[1]) > 0