from src.agent import (
    route_question,
)


# ============================================================
# TOOL
# ============================================================

def test_tool_route():

    route = route_question(
        "calculate 5 + 5"
    )

    assert route == "tool"


# ============================================================
# RAG
# ============================================================

def test_rag_route():

    route = route_question(
        "What is the internship duration?"
    )

    assert route == "rag"


# ============================================================
# CHAT
# ============================================================

def test_chat_route():

    route = route_question(
        "Hello"
    )

    assert route == "chat"