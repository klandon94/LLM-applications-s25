"""
Author: Kenny Landon
Date: 6/6/25
Description: Project 4 - Blackjack Strategy Coach & EV Simulator

Populates ChromaDB with complete basic blackjack strategy including hard totals, soft totals, and pairs.
"""
import os
import chromadb
from chromadb.utils import embedding_functions

def create_vector_db():
    """
    Builds and populates ChromaDB with full basic blackjack strategy data.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    embed_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name="text-embedding-3-small",
        dimensions=512
    )
    client = chromadb.PersistentClient(path=".chroma_persistent_db")
    collection = client.get_or_create_collection("blackjack_strategy", embedding_function=embed_fn)

    docs, ids, metadatas = [], [], []
    i = 0

    # Hard totals
    for total in range(5, 22):
        for dealer in range(2, 12):
            if total <= 8:
                action = "hit"
                reason = f"Total {total} is too low; always hit."
            elif total == 9 and dealer in [3,4,5,6]:
                action = "double"
                reason = "9 vs 3–6 is a classic double down."
            elif total == 10 and dealer < 10:
                action = "double"
                reason = "10 vs 2–9 is a strong double down."
            elif total == 11:
                action = "double"
                reason = "Always double on 11."
            elif total == 12 and dealer in [4,5,6]:
                action = "stand"
                reason = "12 vs 4–6 should stand."
            elif 13 <= total <= 16 and dealer <= 6:
                action = "stand"
                reason = f"{total} vs {dealer} is favorable; stand."
            elif total >= 17:
                action = "stand"
                reason = f"Always stand on {total}."
            else:
                action = "hit"
                reason = f"Hit to avoid dealer's advantage."

            desc = f"If you have {total} and the dealer shows {dealer}, you should {action.upper()} because {reason}"
            docs.append(desc)
            ids.append(f"hard_{total}_{dealer}")
            metadatas.append({"type": "hard", "player": str(total), "dealer": str(dealer)})
            i += 1

    # Soft totals (A2 to A9)
    for second_card in range(2, 10):
        hand = f"A{second_card}"
        for dealer in range(2, 12):
            val = 11 + second_card
            if val <= 17:
                if dealer in [4,5,6]:
                    action = "double"
                    reason = f"Soft {val} vs {dealer} is a strong double down."
                else:
                    action = "hit"
                    reason = f"Soft {val} is too weak; hit."
            elif val == 18:
                if dealer in [2,3,4,5,6]:
                    action = "double"
                    reason = "Soft 18 vs 2–6 is a double opportunity."
                elif dealer in [7,8]:
                    action = "stand"
                    reason = "Soft 18 vs 7, 8 is a stand."
                else:
                    action = "hit"
                    reason = "Soft 18 vs strong dealer card; hit."
            elif val == 19:
                if dealer == 6:
                    action = "double"
                    reason = "Soft 19 vs 6 is a double opportunity."
                else:
                    action = "stand"
                    reason = "Stand on all soft 19s (besides vs 6)."
            else:
                action = "stand"
                reason = "Stand on all soft 20s."

            desc = f"If you have {hand} and the dealer shows {dealer}, you should {action.upper()} because {reason}"
            docs.append(desc)
            ids.append(f"soft_{hand}_{dealer}")
            metadatas.append({"type": "soft", "player": hand, "dealer": str(dealer)})
            i += 1

    # Pairs (22 to AA)
    pair_values = [2,3,4,5,6,7,8,9,10,11]
    for val in pair_values:
        pair = f"{val}{val}" if val != 11 else "AA"
        for dealer in range(2, 12):
            if val == 11:
                action = "split"
                reason = "Always split Aces."
            elif val == 10:
                action = "stand"
                reason = "Always stand on 10-10. Strong total of 20."
            elif val == 9: 
                if dealer in [2,3,4,5,6,8,9]:
                    action = "split"
                    reason = "Split 9s against 2–6, 8–9."
                elif dealer in [7, 10, 11]:
                    action = "stand"
                    reason = "Stand on 9-9 vs 7, 10, or A."
            elif val == 8:
                action = "split"
                reason = "Always split 8s."
            elif val == 7 and dealer <= 7:
                action = "split"
                reason = "Split 7s vs 2–7."
            elif val == 6 and dealer <= 6:
                action = "split"
                reason = "Split 6s vs 2–6."
            elif val == 5:
                action = "double" if dealer in [2,3,4,5,6,7,8,9] else "hit"
                reason = "Treat 5-5 as hard 10; do not split. Double vs 2–9, otherwise hit."
            elif val == 4 and dealer in [5,6]:
                action = "split"
                reason = "Split 4s vs 5–6."
            elif val == 3 and dealer <= 7:
                action = "split"
                reason = "Split 3s vs 2–7."
            elif val == 2 and dealer <= 7:
                action = "split"
                reason = "Split 2s vs 2–7."
            else:
                action = "hit"
                reason = "Do not split; hit instead."

            desc = f"If you have {pair} and the dealer shows {dealer}, you should {action.upper()} because {reason}"
            docs.append(desc)
            ids.append(f"pair_{pair}_{dealer}")
            metadatas.append({"type": "pair", "player": pair, "dealer": str(dealer)})
            i += 1

    collection.add(documents=docs, ids=ids, metadatas=metadatas)
    print(f"\nChromaDB populated with {i} strategy documents.")

if __name__ == "__main__":
    create_vector_db()