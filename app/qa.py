from app.rag import generate_answer


def handle_meta_question(question: str):
    q = question.lower()

    if "why did it say i don't know" in q:
        return (
            "• The resume does not explicitly contain the requested information.\n"
            "• The system avoids assumptions or inference.\n"
            "• When data is missing, it safely responds with "
            "'I don't know based on the provided resume.'"
        )

    if "how does this system work" in q or "how does this rag system work" in q:
        return (
            "• Extracts resume text from PDF.\n"
            "• Chunks text with overlap.\n"
            "• Converts chunks into embeddings using MiniLM.\n"
            "• Retrieves relevant chunks via FAISS.\n"
            "• Generates answers using local LLaMA with strict grounding."
        )

    if "what happens if information is missing" in q:
        return (
            "• The system does not hallucinate.\n"
            "• It returns a safe fallback response."
        )

    return None


def answer_question(question: str) -> str:
    meta = handle_meta_question(question)
    if meta:
        return meta

    return generate_answer(question)