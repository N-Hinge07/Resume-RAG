print("🔥 MAIN.PY IS EXECUTING 🔥")

from app.qa import answer_question


if __name__ == "__main__":
    print("=== RESUME Q&A SYSTEM (CLI) ===")
    print("Type 'exit' to quit\n")

    while True:
        question = input("Ask a question: ").strip()

        if question.lower() == "exit":
            break

        answer = answer_question(question)
        print("\nAnswer:\n", answer)
        print("-" * 50)