import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000/chat")

st.set_page_config(
    page_title="Knowledge AI Assistant",
    page_icon="📚",
    layout="wide"
)


# ---------- Helper functions ----------

def show_sources(sources):
    """Show the file and page for each source."""
    if sources:
        with st.expander("View sources"):
            for source in sources:
                st.write(
                    f"**File:** {source.get('source')}  |  "
                    f"**Page:** {source.get('page')}"
                )


def ask_api(question):
    """Send the question to FastAPI. Returns (answer, sources)."""
    try:
        response = requests.post(
            API_URL,
            json={"question": question},
            timeout=180
        )
        response.raise_for_status()
        result = response.json()

        return (
            result.get("answer", "No answer returned."),
            result.get("sources", [])
        )

    except requests.exceptions.ConnectionError:
        return "Cannot connect to the API. Start FastAPI first (Terminal 1).", []

    except requests.exceptions.Timeout:
        return "The answer took too long. Please try again.", []

    except requests.exceptions.HTTPError:
        try:
            detail = response.json().get("detail", "API error")
        except ValueError:
            detail = "API error"
        return f"API error: {detail}", []

    except Exception as error:
        return f"Unexpected error: {error}", []


# ---------- Page header ----------

st.title("📚 Knowledge AI Assistant")
st.caption("Ask questions about your PDF documents. Answers come with sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------- Sidebar ----------

with st.sidebar:
    st.header("Knowledge AI")
    st.write("Your personal document assistant.")
    st.divider()

    st.subheader("Features")
    st.write("- PDF document search")
    st.write("- AI-powered answers")
    st.write("- Source references")
    st.write("- Chat history")
    st.divider()

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by Ollama, ChromaDB, LangChain, FastAPI and Streamlit")


# ---------- Chat history ----------

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))


# ---------- New question ----------

question = st.chat_input("Ask anything about your PDF documents...")

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            answer, sources = ask_api(question)

        st.markdown(answer)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )