"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Tool for querying basic strategy entries from a ChromaDB vector database.
"""
import os
import chromadb
from chromadb.utils import embedding_functions

class StrategyRetriever:
    """
    ChromaDB-based retriever for blackjack strategy suggestions.
    """
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        self.embed_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=api_key,
            model_name="text-embedding-3-small",
            dimensions=512
        )
        self.client = chromadb.PersistentClient(path=".chroma_persistent_db")
        self.collection = self.client.get_or_create_collection("blackjack_strategy", embedding_function=self.embed_fn)

    def query(self, player_hand, dealer_card):
        """
        Queries ChromaDB with player's hand and dealer card. Returns the best strategy action and reason if found.

        Args:
            player_hand (str): the player's hand (e.g. "16", "A8", "88")
            dealer_card (str or int): the dealer's upcard (e.g. "10", "A", "2")

        Returns:
            dict: {"action": "hit", "reason": "..."} if found, else None
        """
        player = str(player_hand).replace('"', '').replace("'", '').strip().upper()
        dealer = str(dealer_card).replace('"', '').replace("'", '').strip()

        # Try exact metadata match first
        exact = self.collection.get(
            where={"$and":[{"player": player}, {"dealer": dealer}]},
            include=["documents"]
        )
        if exact["documents"]:
            doc = exact["documents"][0]
            return {
                "action": self._infer_action(doc),
                "reason": doc
            }

        # Fallback to vector search
        query = f"What should I do with {player} against dealer {dealer}?"
        results = self.collection.query(query_texts=[query], n_results=3)
        for doc in results["documents"][0]:
            if player in doc and f"dealer shows {dealer}" in doc:
                return {
                    "action": self._infer_action(doc),
                    "reason": doc
                }

        return None

    def _infer_action(self, doc):
        """
        Infers the blackjack action from the strategy sentence.

        Args:
            doc (str): the document string

        Returns:
            str: one of ["hit", "stand", "double", "split"]
        """
        doc_upper = doc.upper()
        if "SPLIT" in doc_upper:
            return "split"
        elif "DOUBLE" in doc_upper:
            return "double"
        elif "STAND" in doc_upper:
            return "stand"
        else:
            return "hit"

    # def query(self, player_hand, dealer_card):
    #     """
    #     Queries ChromaDB with player's hand and dealer card. Returns the best strategy action and reason if found.

    #     Args:
    #         player_hand (str): the player's hand (e.g. "16", "A8", "88")
    #         dealer_card (str or int): the dealer's upcard (e.g. "10", "A", "2")

    #     Returns:
    #         dict: {"action": "hit", "reason": "..."} if found, else None
    #     """
    #     query = f"What should I do with {player_hand} against dealer {dealer_card}?"
    #     results = self.collection.query(query_texts=[query], n_results=1)
    #     if results["documents"]:
    #         doc = results["documents"][0][0]
    #         if "should" in doc:
    #             action = "hit"
    #             doc_upper = doc.upper()
    #             if "STAND" in doc_upper:
    #                 action = "stand"
    #             elif "DOUBLE" in doc_upper:
    #                 action = "double"
    #             elif "SPLIT" in doc_upper:
    #                 action = "split"
    #             return {"action": action.lower(), "reason": doc}
    #     return None