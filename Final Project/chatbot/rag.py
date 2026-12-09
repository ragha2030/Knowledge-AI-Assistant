import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama

load_dotenv()

VECTOR_DIR = os.getenv("VECTOR_DIR", "vector_db")
COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_base")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")
TOP_K = int(os.getenv("TOP_K", "4"))

# Same embedding model as ingestion, so the search matches
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

vector_store = Chroma(
    collection_name=COLLECTION,
    persist_directory=VECTOR_DIR,
    embedding_function=embeddings
)

# temperature=0 gives steady, factual answers
llm = ChatOllama(model=CHAT_MODEL, temperature=0)


def ask_question(question: str) -> dict:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    # Step 1: Find the most similar chunks
    matches = vector_store.similarity_search_with_score(
        question,
        k=TOP_K
    )

    if not matches:
        return {
            "answer": (
                "I could not find relevant information "
                "in the uploaded documents."
            ),
            "sources": []
        }

    # Step 2: Build the context and the source list
    context_parts = []
    sources = []
    seen = set()

    for document, score in matches:

        source = os.path.basename(
            document.metadata.get("source", "Unknown file")
        )

        page = document.metadata.get("page")

        # PDF pages start at 0 in the metadata, so add 1
        page_display = page + 1 if isinstance(page, int) else page

        context_parts.append(
            f"Source: {source}, Page: {page_display}\n"
            f"{document.page_content}"
        )

        # Show each file + page only once
        if (source, page_display) not in seen:
            seen.add((source, page_display))
            sources.append({
                "source": source,
                "page": page_display,
                "distance": round(float(score), 4)
            })

    context = "\n\n---\n\n".join(context_parts)

    # Step 3: Ask the model to answer from the context only
    prompt = f"""
You are a careful Knowledge AI Assistant.

Answer using only the provided context.

If the answer is unavailable, say:
"I could not find that information in the uploaded documents."

Do not invent facts.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": sources
    }


if __name__ == "__main__":

    print("Knowledge AI Assistant is ready! Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            break

        try:
            result = ask_question(question)

            print("\nAssistant:")
            print(result["answer"])

            print("\nSources:")
            for source in result["sources"]:
                print(f"- {source['source']} (page {source['page']})")

        except Exception as error:
            print(f"Error: {error}")