# DStarix AI Assistant

DStarix AI Assistant is a document-based AI assistant built with Python and Streamlit.

## Features

- Upload PDF and TXT documents
- Extract and process document content
- Split documents into chunks
- Create vector embeddings
- Store document vectors
- Retrieve relevant document content
- Ask questions about uploaded documents
- Streamlit web interface
- Chat history
- Clear chat functionality

## Project Structure

```text
dstarix-ai-assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── src/
│   ├── agent.py
│   ├── chatbot.py
│   ├── config.py
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── llm.py
│   ├── memory.py
│   ├── rag_chain.py
│   ├── retriever.py
│   ├── tools.py
│   ├── utils.py
│   └── vector_store.py
│
├── data/
│
└── tests/