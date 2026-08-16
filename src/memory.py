from langchain_core.messages import (
    HumanMessage,
    AIMessage,
)


# ============================================================
# MEMORY CLASS
# ============================================================

class ConversationMemory:
    """
    Stores conversation messages during the current chat session.
    """

    def __init__(self):

        self.messages = []

    # --------------------------------------------------------
    # ADD USER MESSAGE
    # --------------------------------------------------------

    def add_user_message(
        self,
        message: str,
    ):

        self.messages.append(
            HumanMessage(
                content=message
            )
        )

    # --------------------------------------------------------
    # ADD AI MESSAGE
    # --------------------------------------------------------

    def add_ai_message(
        self,
        message: str,
    ):

        self.messages.append(
            AIMessage(
                content=message
            )
        )

    # --------------------------------------------------------
    # GET HISTORY
    # --------------------------------------------------------

    def get_messages(self):

        return self.messages

    # --------------------------------------------------------
    # CLEAR MEMORY
    # --------------------------------------------------------

    def clear(self):

        self.messages = []

    # --------------------------------------------------------
    # MEMORY SIZE
    # --------------------------------------------------------

    def count(self):

        return len(
            self.messages
        )