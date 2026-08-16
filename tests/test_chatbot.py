from src.chatbot import (
    DStarixAssistant,
)


# ============================================================
# TOOL ROUTE
# ============================================================

def test_tool_route():

    bot = (
        DStarixAssistant()
    )

    result = (
        bot.process_question(
            "calculate 5 + 5"
        )
    )

    assert (
        result["route"]
        == "tool"
    )


# ============================================================
# CHAT ROUTE
# ============================================================

def test_chat_route():

    bot = (
        DStarixAssistant()
    )

    result = (
        bot.process_question(
            "hello"
        )
    )

    assert (
        result["route"]
        == "chat"
    )


# ============================================================
# MEMORY UPDATE
# ============================================================

def test_memory_updated():

    bot = (
        DStarixAssistant()
    )

    bot.process_question(
        "hello"
    )

    assert (
        bot.memory.count()
        == 2
    )