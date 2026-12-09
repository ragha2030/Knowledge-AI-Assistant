from pathlib import Path
import shutil
import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from pypdf import PdfReader

# Load environment variables
load_dotenv()

# Configuration
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
VECTOR_DIR = Path(os.getenv("VECTOR_DIR", "vector_db"))

COLLECTION = os.getenv(
    "CHROMA_COLLECTION", "knowledge_base"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "nomic-embed-text"
)


def main():

    # Step 1: Check PDF folder
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"PDF folder not found: {DATA_DIR.resolve()}"
        )

    pdf_files = list(DATA_DIR.rglob("*.pdf"))

    if not pdf_files:
        raise RuntimeError(
            f"No PDF files found inside {DATA_DIR.resolve()}"
        )

    print(f"Found {len(pdf_files)} PDF files.")

    # Step 2: Load PDF documents
    pages = []

    for pdf_file in pdf_files:
        reader = PdfReader(str(pdf_file))

        for page_number, pdf_page in enumerate(reader.pages, start=1):
            text = pdf_page.extract_text() or ""
            pages.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": str(pdf_file),
                        "page": page_number,
                    },
                )
            )

    # Remove pages without extractable text
    pages = [
        page for page in pages
        if page.page_content.strip()
    ]

    if not pages:
        raise RuntimeError(
            "No selectable text was extracted. "
            "These PDFs may be scanned; OCR is needed."
        )

    print(f"Loaded {len(pages)} pages with text.")

    # Step 3: Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(pages)

    if not chunks:
        raise RuntimeError("No text chunks were created.")

    print(f"Created {len(chunks)} chunks.")

    # Step 4: Initialize embedding model
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    # Step 5: Remove old vector database
    if VECTOR_DIR.exists():
        shutil.rmtree(VECTOR_DIR)

    VECTOR_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Step 6: Store embeddings in ChromaDB
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=str(VECTOR_DIR)
    )

    # Step 7: Display results
    print("\nIngestion completed successfully.")

    print(f"PDF files: {len(pdf_files)}")
    print(f"Text pages: {len(pages)}")
    print(f"Chunks indexed: {len(chunks)}")

    print(f"Vector database: {VECTOR_DIR.resolve()}")


if __name__ == "__main__":
    main()