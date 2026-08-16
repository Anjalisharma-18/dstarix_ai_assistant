from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import GEMINI_API_KEY


# ============================================================
# RAG SETTINGS
# ============================================================

DEFAULT_MODEL = "gemini-3.5-flash"

NOT_AVAILABLE_MESSAGE = (
    "This information is not available "
    "in the uploaded documents."
)


# ============================================================
# CREATE LLM
# ============================================================

def get_rag_llm():
    """
    Create the Gemini model used for RAG answer generation.
    """

    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is missing. "
            "Please check your .env file."
        )

    return ChatGoogleGenerativeAI(
        model=DEFAULT_MODEL,
        temperature=0,
        google_api_key=GEMINI_API_KEY,
    )


# ============================================================
# CREATE RAG PROMPT
# ============================================================

def create_rag_prompt() -> ChatPromptTemplate:
    """
    Create the prompt that instructs Gemini to answer
    only from the retrieved document context.
    """

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a document question-answering assistant.

Your job is to answer the user's question using ONLY
the information provided in the document context.

IMPORTANT RULES:

1. Do not use outside knowledge.
2. Do not invent information.
3. Do not make up facts.
4. If the answer is clearly present in the context,
   answer using that information.
5. If the answer cannot be found in the context,
   respond exactly with:

"This information is not available in the uploaded documents."

DOCUMENT CONTEXT:
{context}
""",
            ),
            (
                "human",
                "{question}",
            ),
        ]
    )


# ============================================================
# FORMAT DOCUMENTS AS CONTEXT
# ============================================================

def format_documents(
    documents: list[Document],
) -> str:
    """
    Convert retrieved documents into a context string.
    """

    if not documents:
        return ""

    context_parts = []

    for index, document in enumerate(
        documents,
        start=1,
    ):

        source = document.metadata.get(
            "source",
            "unknown",
        )

        chunk_index = document.metadata.get(
            "chunk_index",
            index - 1,
        )

        context_parts.append(
            f"""
Document Chunk {index}
Source: {source}
Chunk Index: {chunk_index}

Content:
{document.page_content}
"""
        )

    return "\n".join(context_parts)


# ============================================================
# FORMAT SOURCE INFORMATION
# ============================================================

def format_sources(
    documents: list[Document],
) -> list[dict]:
    """
    Extract useful source information from retrieved documents.

    Source information can include:

    - filename
    - page number
    - chunk index
    """

    sources = []

    for document in documents:

        metadata = document.metadata or {}

        source = metadata.get(
            "source",
            "Unknown source",
        )

        page = metadata.get(
            "page",
            None,
        )

        chunk_index = metadata.get(
            "chunk_index",
            None,
        )

        source_info = {
            "source": source,
            "page": page,
            "chunk_index": chunk_index,
        }

        sources.append(source_info)

    return sources


# ============================================================
# GENERATE RAG ANSWER
# ============================================================

def generate_rag_answer(
    retriever,
    question: str,
) -> dict:
    """
    Complete RAG pipeline:

    Question
        ↓
    Retriever
        ↓
    Relevant documents
        ↓
    Context
        ↓
    Gemini
        ↓
    Answer + sources
    """

    # --------------------------------------------------------
    # Validate question
    # --------------------------------------------------------

    if not question or not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    # --------------------------------------------------------
    # Retrieve documents
    # --------------------------------------------------------

    documents = retriever.invoke(
        question.strip()
    )

    # --------------------------------------------------------
    # Handle no retrieved documents
    # --------------------------------------------------------

    if not documents:

        return {
            "answer": NOT_AVAILABLE_MESSAGE,
            "sources": [],
            "documents": [],
        }

    # --------------------------------------------------------
    # Format context
    # --------------------------------------------------------

    context = format_documents(
        documents
    )

    if not context.strip():

        return {
            "answer": NOT_AVAILABLE_MESSAGE,
            "sources": [],
            "documents": documents,
        }

    # --------------------------------------------------------
    # Create prompt
    # --------------------------------------------------------

    prompt = create_rag_prompt()

    # --------------------------------------------------------
    # Create Gemini model
    # --------------------------------------------------------

    llm = get_rag_llm()

    # --------------------------------------------------------
    # Generate response
    # --------------------------------------------------------

    messages = prompt.format_messages(
        context=context,
        question=question.strip(),
    )

    response = llm.invoke(
        messages
    )

    # --------------------------------------------------------
    # Extract response text
    # --------------------------------------------------------

    content = response.content

    if isinstance(content, str):

        answer = content.strip()

    elif isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":

                    text_parts.append(
                        item.get("text", "")
                    )

            elif isinstance(item, str):

                text_parts.append(item)

        answer = "\n".join(
            text_parts
        ).strip()

    else:

        answer = str(content).strip()

    # --------------------------------------------------------
    # Safety fallback
    # --------------------------------------------------------

    if not answer:

        answer = NOT_AVAILABLE_MESSAGE

    # --------------------------------------------------------
    # Prepare source information
    # --------------------------------------------------------

    sources = format_sources(
        documents
    )

    # --------------------------------------------------------
    # Return final result
    # --------------------------------------------------------

    return {
        "answer": answer,
        "sources": sources,
        "documents": documents,
    }