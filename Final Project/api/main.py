import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chatbot.rag import ask_question

# Show errors in the terminal
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Knowledge AI Assistant",
    description="PDF-based RAG chatbot API",
    version="1.0.0"
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


@app.get("/")
def home():
    return {"message": "Knowledge AI Assistant API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat")
def chat(request: ChatRequest):

    try:
        return ask_question(request.question)

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Chat processing failed")
        raise HTTPException(
            status_code=500,
            detail="Chat processing failed. Check the API terminal for details."
        )