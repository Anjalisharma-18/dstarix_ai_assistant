# ============================================================
# ROUTER
# ============================================================

def route_question(
    question: str,
) -> str:
    """
    Decide where a question should go.

    Returns:

    - chat
    - rag
    - tool
    """

    question = question.lower()

    # Tool keywords

    if any(
        keyword in question
        for keyword in [
            "calculate",
            "+",
            "-",
            "*",
            "/",
            "date",
            "today",
        ]
    ):
        return "tool"

    # RAG keywords

    if any(
        keyword in question
        for keyword in [
            "document",
            "pdf",
            "file",
            "internship",
        ]
    ):
        return "rag"

    # Default

    return "chat"