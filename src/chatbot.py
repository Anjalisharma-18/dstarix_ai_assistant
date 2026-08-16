from src.agent import route_question
from src.memory import ConversationMemory
from src.tools import (
    calculator_tool,
    current_date_tool,
)
from src.rag_chain import generate_rag_answer


# ============================================================
# CHATBOT SERVICE
# ============================================================

class DStarixAssistant:

    def __init__(
        self,
        retriever=None,
    ):

        self.memory = (
            ConversationMemory()
        )

        self.retriever = retriever

    # --------------------------------------------------------
    # PROCESS QUESTION
    # --------------------------------------------------------

    def process_question(
        self,
        question: str,
    ):

        route = route_question(
            question
        )

        sources = []

        # ====================================================
        # TOOL
        # ====================================================

        if route == "tool":

            if (
                "date" in question.lower()
                or "today" in question.lower()
            ):

                answer = (
                    current_date_tool()
                )

            else:

                expression = (
                    question
                    .replace(
                        "calculate",
                        ""
                    )
                    .strip()
                )

                answer = (
                    calculator_tool(
                        expression
                    )
                )

        # ====================================================
        # RAG
        # ====================================================

        elif route == "rag":

            if self.retriever is None:

                answer = (
                    "No documents have been processed yet."
                )

            else:

                rag_result = (
                    generate_rag_answer(
                        retriever=self.retriever,
                        question=question,
                    )
                )

                answer = (
                    rag_result["answer"]
                )

                sources = (
                    rag_result["sources"]
                )

        # ====================================================
        # CHAT
        # ====================================================

        else:

            answer = (
                "Normal chat response"
            )

        # ====================================================
        # MEMORY
        # ====================================================

        self.memory.add_user_message(
            question
        )

        self.memory.add_ai_message(
            answer
        )

        return {
            "route": route,
            "answer": answer,
            "sources": sources,
        }