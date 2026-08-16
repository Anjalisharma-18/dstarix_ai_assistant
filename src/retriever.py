from typing import List

from langchain_core.documents import Document

from src.embeddings import get_embeddings


def create_retriever(
    texts: List[str],
    source: str,
    k: int = 2,
):
    """
    Create a vector-store retriever from a list of text strings.
    """

    if not texts:
        raise ValueError("Texts cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than 0.")

    documents = [
        Document(
            page_content=text,
            metadata={"source": source},
        )
        for text in texts
        if text and text.strip()
    ]

    if not documents:
        raise ValueError("No valid documents were provided.")

    embeddings = get_embeddings()

    from langchain_community.vectorstores import FAISS

    vector_store = FAISS.from_documents(
        documents,
        embeddings,
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": k}
    )

    return retriever


def retrieve_documents(
    retriever,
    question: str,
):
    """
    Retrieve documents relevant to the user's question.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if retriever is None:
        raise ValueError("Retriever cannot be None.")

    documents = retriever.invoke(question)

    return documents