"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Utility script to inspect contents of the ChromaDB blackjack_strategy collection.
"""
import os
import chromadb
from chromadb.utils import embedding_functions

def verify_chroma():
    """
    Verifies and displays contents of the ChromaDB strategy collection.
    Lists sample documents, allows for quick keyword query, and reports total count.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    embed_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
        dimensions=512
    )
    client = chromadb.PersistentClient(path=".chroma_persistent_db")
    collection = client.get_or_create_collection("blackjack_strategy", embedding_function=embed_fn)

    print("\nVerifying ChromaDB Collection: 'blackjack_strategy'\n")

    metadata = collection.get(include=[])
    print(f"Total documents in DB: {len(metadata['ids'])}\n")

    print("Sample entries:")
    soft_sample = collection.get(where={"type": "soft"}, include=["documents"])
    for i, doc in enumerate(soft_sample["documents"]):
        print(f"{i+1}. {doc}")

    # Test query
    query = input("\nEnter a hand to test retrieval (e.g. '99 vs 3') or press Enter to skip: ")
    if query:
        natural_query = f"What should I do with {query}?"
        results = collection.query(query_texts=[natural_query], n_results=3)
        print("\nTop matches:")
        for i, doc in enumerate(results["documents"][0]):
            print(f"{i+1}. {doc}")


if __name__ == "__main__":
    verify_chroma()