import streamlit as st

from src.chatbot import DStarixAssistant
from src.document_processor import process_document
from src.vector_store import create_vector_store


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="DStarix AI Assistant",
    page_icon="🤖",
    layout="wide",
)

# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "assistant" not in st.session_state:
    st.session_state.assistant = DStarixAssistant()

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("📄 Documents")

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
    )

    if uploaded_file:

        try:

            document_data = process_document(
                uploaded_file
            )

            vector_store = create_vector_store(
                texts=document_data["chunks"],
                source=document_data["filename"],
            )

            st.session_state.vector_store = (
                vector_store
            )

            st.success(
                f"Processed: {document_data['filename']}"
            )

            st.write(
                f"Chunks: {document_data['chunk_count']}"
            )

        except Exception as e:

            st.error(str(e))

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.session_state.vector_store = None

        st.rerun()


# ============================================================
# MAIN PAGE
# ============================================================

st.title("🤖 DStarix AI Assistant")

st.markdown(
    """
Ask questions about your uploaded documents.
"""
)

# ============================================================
# CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ============================================================
# USER INPUT
# ============================================================

question = st.chat_input(
    "Ask a question..."
)

if question:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            if (
                st.session_state.vector_store
                is None
            ):

                answer = (
                    "Please upload a document first."
                )

            else:

                docs = (
                    st.session_state.vector_store
                    .similarity_search(
                        question,
                        k=3,
                    )
                )

                if not docs:

                    answer = (
                        "No relevant information found."
                    )

                else:

                    answer = "\n\n".join(
                        doc.page_content
                        for doc in docs
                    )

            st.markdown(answer)

        except Exception as e:

            answer = str(e)

            st.error(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
        }
    )