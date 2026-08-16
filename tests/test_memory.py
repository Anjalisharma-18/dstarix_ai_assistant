from src.memory import (
    ConversationMemory,
)


# ============================================================
# TEST 1
# ============================================================

def test_memory_add_messages():

    memory = (
        ConversationMemory()
    )

    memory.add_user_message(
        "Hello"
    )

    memory.add_ai_message(
        "Hi there"
    )

    assert (
        memory.count()
        == 2
    )


# ============================================================
# TEST 2
# ============================================================

def test_memory_clear():

    memory = (
        ConversationMemory()
    )

    memory.add_user_message(
        "Hello"
    )

    memory.clear()

    assert (
        memory.count()
        == 0
    )


# ============================================================
# TEST 3
# ============================================================

def test_memory_history():

    memory = (
        ConversationMemory()
    )

    memory.add_user_message(
        "Question"
    )

    memory.add_ai_message(
        "Answer"
    )

    messages = (
        memory.get_messages()
    )

    assert (
        len(messages)
        == 2
    )