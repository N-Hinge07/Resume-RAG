from fastapi import FastAPI
from pydantic import BaseModel

from app.qa import answer_question

app = FastAPI(
    title="Resume Q&A Assistant (RAG)",
    description="Demo-ready RAG system for resume screening",
    version="1.0"
)


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QuestionRequest):
    answer = answer_question(payload.question)
    return {"answer": answer}