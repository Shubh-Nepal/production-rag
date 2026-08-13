from rag_pipeline import run_rag

def start_chat():
    print("RAG Chat Started!")
    print("Type 'quit' to exit.\n")

    while True:
        question = input("Your Question: ")

        if question.lower() == "quit":
            print("Goodbye!")
            break

        result = run_rag(question)

        print("\nAnswer:\n")
        print(result["answer"])

        if result["claims"]:
            print("\nCitations:")

            for claim in result["claims"]:
                print(
                    f"- {claim['text']} [{claim['citation']}]"
                )

        print("\nRetrieved Documents:")

        for i, item in enumerate(
            result["retrieved_documents"],
            start=1
        ):
            doc = item["document"]
            score = item["score"]

            print(f"\nDocument {i}")
            print(f"Reranker score: {score}")
            print(f"Source: {doc.metadata.get('source')}")
            print(doc.page_content[:500])
            print("-" * 60)

if __name__ == "__main__":
    start_chat()