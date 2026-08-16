from io import BytesIO
import re

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# SUPPORTED FILE TYPES
# ============================================================

SUPPORTED_FILE_TYPES = ["pdf", "txt"]


# ============================================================
# CHUNK SETTINGS
# ============================================================

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200


# ============================================================
# VALIDATE FILE TYPE
# ============================================================

def validate_file_type(file_name: str) -> bool:
    """
    Check whether the uploaded file is PDF or TXT.
    """

    extension = file_name.lower().split(".")[-1]

    return extension in SUPPORTED_FILE_TYPES


# ============================================================
# GET FILE TYPE
# ============================================================

def get_file_type(file_name: str) -> str:
    """
    Return the file extension in uppercase.
    """

    extension = file_name.lower().split(".")[-1]

    return extension.upper()


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text: str) -> str:
    """
    Clean extracted document text.

    Operations:
    1. Replace multiple spaces with one space.
    2. Remove excessive blank lines.
    3. Remove leading/trailing whitespace.
    """

    if not text:
        return ""

    # Replace multiple spaces/tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Reduce multiple blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    # Remove unnecessary whitespace
    text = text.strip()

    return text


# ============================================================
# EXTRACT PDF TEXT
# ============================================================

def extract_pdf_text(file_bytes: bytes) -> tuple[str, int]:
    """
    Extract text from a PDF.

    Returns:
        tuple:
            extracted text
            number of pages
    """

    pdf_file = BytesIO(file_bytes)

    reader = PdfReader(pdf_file)

    pages_text = []

    for page in reader.pages:

        page_text = page.extract_text() or ""

        if page_text.strip():
            pages_text.append(page_text)

    full_text = "\n\n".join(pages_text)

    return full_text, len(reader.pages)


# ============================================================
# EXTRACT TXT TEXT
# ============================================================

def extract_txt_text(file_bytes: bytes) -> str:
    """
    Extract text from a TXT file.
    """

    try:

        text = file_bytes.decode("utf-8")

    except UnicodeDecodeError:

        # Fallback for files saved using another common encoding
        text = file_bytes.decode(
            "utf-8",
            errors="replace",
        )

    return text


# ============================================================
# SPLIT TEXT INTO CHUNKS
# ============================================================

def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split document text into smaller chunks.

    RecursiveCharacterTextSplitter tries to split text
    at natural boundaries such as paragraphs and sentences.
    """

    if not text.strip():
        return []

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            "",
        ],
    )

    chunks = splitter.split_text(text)

    return [
        chunk.strip()
        for chunk in chunks
        if chunk.strip()
    ]


# ============================================================
# PROCESS UPLOADED DOCUMENT
# ============================================================

def process_document(
    uploaded_file,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> dict:
    """
    Complete document-processing pipeline:

    Uploaded file
        ↓
    Validation
        ↓
    Text extraction
        ↓
    Cleaning
        ↓
    Chunking

    Returns document information and chunks.
    """

    file_name = uploaded_file.name

    # --------------------------------------------------------
    # Validate file
    # --------------------------------------------------------

    if not validate_file_type(file_name):

        raise ValueError(
            "Unsupported file type. "
            "Please upload a PDF or TXT file."
        )

    # --------------------------------------------------------
    # Read file
    # --------------------------------------------------------

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:

        raise ValueError(
            "The uploaded file is empty."
        )

    # --------------------------------------------------------
    # PDF
    # --------------------------------------------------------

    if file_name.lower().endswith(".pdf"):

        raw_text, page_count = extract_pdf_text(
            file_bytes
        )

    # --------------------------------------------------------
    # TXT
    # --------------------------------------------------------

    elif file_name.lower().endswith(".txt"):

        raw_text = extract_txt_text(
            file_bytes
        )

        page_count = None

    else:

        raise ValueError(
            "Unable to process this file."
        )

    # --------------------------------------------------------
    # Clean text
    # --------------------------------------------------------

    cleaned_text = clean_text(raw_text)

    if not cleaned_text:

        raise ValueError(
            "No readable text was found in the document."
        )

    # --------------------------------------------------------
    # Create chunks
    # --------------------------------------------------------

    chunks = split_text_into_chunks(
        cleaned_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:

        raise ValueError(
            "No text chunks could be created."
        )

    # --------------------------------------------------------
    # Return processed document
    # --------------------------------------------------------

    return {
        "filename": file_name,
        "file_type": get_file_type(file_name),
        "pages": page_count,
        "size_bytes": len(file_bytes),
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "chunks": chunks,
        "chunk_count": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }