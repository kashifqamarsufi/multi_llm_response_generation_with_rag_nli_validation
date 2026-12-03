"""
Test Retrieval Module

"""

from retrieval.duckduckgo_retriever import DuckDuckGoRetriever



def main():
    from retrieval.context_processor import ContextProcessor

    print("=" * 100)
    print("RETRIEVAL MODULE TEST")
    print("=" * 100)

    query = input("\nEnter Query : ")

    # ----------------------------------------------------
    # Retriever
    # ----------------------------------------------------

    retriever = DuckDuckGoRetriever()

    print("\nSearching DuckDuckGo...\n")

    documents = retriever.search(

        query=query,

        max_results=5

    )

    if len(documents) == 0:

        print("No documents retrieved.")

        return

    print("=" * 100)
    print("RETRIEVED DOCUMENTS")
    print("=" * 100)

    for i, doc in enumerate(documents, start=1):

        print(f"\nDocument {i}")

        print("-" * 70)

        print("Title :")

        print(doc["title"])

        print()

        print("URL :")

        print(doc["url"])

        print()

        print("Snippet :")

        print(doc["snippet"])

        print()

        print(

            "Content Length :",

            len(doc["content"]),

            "characters"

        )

    # ----------------------------------------------------
    # Context Processor
    # ----------------------------------------------------

    processor = ContextProcessor()

    print("\n")
    print("=" * 100)
    print("PROCESSING DOCUMENTS")
    print("=" * 100)

    result = processor.process(

        query=query,

        documents=documents,

        top_k=5

    )

    # ----------------------------------------------------
    # Statistics
    # ----------------------------------------------------

    print()

    print("Documents Retrieved :",

          result["num_documents"])

    print()

    print("Chunks Created :",

          result["num_chunks"])

    # ----------------------------------------------------
    # Retrieved Chunks
    # ----------------------------------------------------

    print("\n")
    print("=" * 100)
    print("TOP RETRIEVED CHUNKS")
    print("=" * 100)

    for i, chunk in enumerate(

        result["retrieved_chunks"],

        start=1

    ):

        print(f"\nChunk {i}")

        print("-" * 70)

        print(

            "Similarity Score :",

            round(chunk["score"], 4)

        )

        print()

        print(

            "Source :",

            chunk["title"]

        )

        print()

        print(

            "URL :",

            chunk["url"]

        )

        print()

        print(chunk["chunk"])

    # ----------------------------------------------------
    # Confidence
    # ----------------------------------------------------

    print("\n")
    print("=" * 100)
    print("RETRIEVAL CONFIDENCE")
    print("=" * 100)

    print()

    print(

        round(

            result["retrieval_confidence"],

            4

        )

    )

    # ----------------------------------------------------
    # Final Context
    # ----------------------------------------------------

    print("\n")
    print("=" * 100)
    print("FINAL CONTEXT")
    print("=" * 100)

    print()

    print(result["context"])

    print("\n")
    print("=" * 100)
    print("RETRIEVAL TEST COMPLETED")
    print("=" * 100)


if __name__ == "__main__":

    main()