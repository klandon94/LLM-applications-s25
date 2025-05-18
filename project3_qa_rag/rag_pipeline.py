"""
Author: Kenny Landon
Date: 5/16/25
Description: Project 3 - Q/A App using Retrieval Augmented Generation

Loads NFL rule PDFs from the 2024 rulebook, chunks the text, and stores vector embeddings in a Chroma collection for 
retrieval-based Q&A. Provides a Streamlit interface to enter questions, generate LLM responses from retrieved chunks, 
maintain chat history, and visualize chunk similarity

Rule PDFs used:
* Rule 5 - Players, Substitutes, Equipment, General Rules (6 pages)
* Rule 8 - Forward Pass, Backward Pass, Fumble (6 pages)
* Rule 12 - Player Conduct (8 pages)
* Rule 14 - Penalty Enforcement (6 pages)
* Rule 16 - Overtime (2 pages)
"""

import chromadb
import tiktoken
import streamlit as st
import fitz # Alias for PyMuPDF
import os
import re
from openai import OpenAI
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ========== Setup and configuration ==========

MODEL = "gpt-4o-mini"
PDF_SOURCE = "./nfl_rulebook_pdfs"

SYSTEM_PROMPT = """
You are a helpful assistant answering questions about the 2024 NFL Rulebook. Please help answer any questions related to
American Football and the NFL - specifically concerning rules and guidelines.

A question like the following:
"How many Super Bowl rings have the Kansas City Chiefs won in its team history?"
Is NOT considered to be in scope because it doesn't have to do with rules and guidelines that are outlined by the rulebook.

If the request is deemed to be out of scope, politely remind the user that you are an assistant whose role is to help answer
questions about the 2024 NFL Rulebook and cannot answer anything unrelated or out of scope.

If the question is split into multiple portions where one portion is relevant and the other is out of scope, answer the in-scope question
and ignore the other portion. For example:

"Why did Frodo and Sam simply not fly the eagles into Mordor and save themselves the trouble of walking there,
and how many penalty yards is an unsportsmanlike conduct?"

In this case, answer the NFL rules related question and ignore the Lord of the Rings portion.
"""

ai_client = OpenAI()
tk_encoding = tiktoken.encoding_for_model(MODEL)
chroma_client = chromadb.PersistentClient(path=".chroma_persistent_db")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
                api_key=ai_client.api_key,
                # specify text-embedding-3-small
                model_name="text-embedding-3-small",
                # specify only 512 dimensions
                dimensions=512
            )

# ========== Helper functions ==========

def load_all_pdfs(folder_path: str) -> list[dict]:
    """
    Loads and extracts text from all PDF files in the specified folder. Returns a list of dictionaries with 'text' and 'source' keys.
    """
    pdfs = []
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            path = os.path.join(folder_path, filename)
            try:
                with fitz.open(path) as doc:
                    text = "\n\n".join([page.get_text() for page in doc])
                    pdfs.append({"source": filename, "text": text})
            except Exception as e:
                print(f"Could not read {filename}: {e}")
    return pdfs


def chunk_documents(docs: list[dict]) -> list[dict]:
    """
    Splits documents into overlapping chunks of size 750 with metadata. Takes into account SECTION/ARTICLE structure as well. 
    Returns a list of chunk dictionaries with 'text' and 'metadata'.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=100,
        length_function=lambda text: len(tk_encoding.encode(text)),
        separators=["\n\n", "\n", ".", " "]
    )
    all_chunks = []

    for doc in docs:
        # Splits into sections
        section_splits = re.split(r"(?=SECTION\s+\d+)", doc["text"])

        for section_text in section_splits:
            section_text = section_text.strip()
            if not section_text:
                continue

            section_match = re.match(r"(SECTION\s+\d+)", section_text)
            section_header = section_match.group(1) if section_match else None

            # Skips sections with no match or that are just headers
            if not section_header or len(section_text.split()) < 10:
                continue

            # Splits section into articles
            article_splits = re.split(r"(?=ARTICLE\s+\d+\.)", section_text)

            for article_text in article_splits:
                article_text = article_text.strip()
                if not article_text:
                    continue

                article_match = re.match(r"(ARTICLE\s+\d+\.)", article_text)
                article_header = article_match.group(1) if article_match else None

                # Skips articles with no match or that are just headers/malformed
                if not article_header or len(article_text.split()) < 10:
                    continue

                # Divides into chunks within each article
                sub_chunks = text_splitter.split_text(article_text)
                for i, chunk in enumerate(sub_chunks):
                    all_chunks.append({
                        "text": chunk,
                        "metadata": {
                            "source": doc["source"],
                            "section": section_header,
                            "article": article_header,
                            "chunk_id": i
                        }
                    })

    return all_chunks


def add_content_to_collection(collection, chunks):
    """
    Adds a list of text chunks and metadata to the specified Chroma vector database collection.
    """
    collection.add(
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        ids = [
            f"{chunk["metadata"]["source"]}_{chunk["metadata"].get("section", "no_section")}_{chunk["metadata"].get("article", "no_article")}_{chunk["metadata"]["chunk_id"]}_{i}"
            for i, chunk in enumerate(chunks)
        ]
    )

def is_safe(client, user_input: str) -> bool:
    """
    Calls Moderation API to determine whether user_input should be flagged as inappropriate
    """
    try:
        response = client.moderations.create(
                    input=user_input,
                    model="omni-moderation-latest"
                )
        result = response.results[0]

        if result.flagged:
            # Filter and display only the categories that are flagged True
            flagged_categories = [category for category, flagged in dict(result.categories).items() if flagged]
            warning_msg = (
                "Input flagged as unsafe. Please try again.\n"
                f"Categories flagged: {", ".join(flagged_categories)}"
            )
            st.warning(warning_msg)
            return False
        else:
            return True

    except Exception as e:
        print(f"Moderation API error: {e}")
        return False


def get_bot_response(client, user_input: str, conv_hist: list) -> str:
    """
    Returns chatbot response and adds to the conversation history
    """
    try:
        conv_hist.append({"role": "user", "content": user_input})

        completion = client.chat.completions.create(
            model=MODEL,
            messages=conv_hist,
            temperature=0.3
        )
        bot_response = completion.choices[0].message.content
        conv_hist.append({"role": "assistant", "content": bot_response})

        return bot_response

    except Exception as e:
        return f"Error: {e}"


def main():
    """
    Main Streamlit app function handling UI, vector search, prompting, and response rendering.
    Also handles the creation of the Chroma persistent vector DB collection
    """
    st.set_page_config(page_title="NFL Rulebook Q&A", layout="centered")
    st.title("🏈 NFL Rulebook Q&A (RAG App)")

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    try:
        collection = chroma_client.get_collection(name="nfl_rules_collection", embedding_function=openai_ef)
        print("Collection already exists. No data was reloaded.")

        # NOTE: Testing getting top-k results
        # results = collection.query(
        #     query_texts=["What happens when a team commits a penalty during a fumble?"],
        #     n_results=2
        # )
        # # View top results
        # for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        #     print(f"\nSource: {meta["source"]}")
        #     print(f"Section: {meta["section"]}")
        #     print(f"Article: {meta["article"]}")
        #     print(f"Chunk:\n{doc[:500]}...")
    except:
        with st.spinner("Creating collection and embedding documents..."):
            collection = chroma_client.create_collection(name="nfl_rules_collection", embedding_function=openai_ef)

            docs = load_all_pdfs(PDF_SOURCE)
            chunks = chunk_documents(docs)
            add_content_to_collection(collection, chunks)

        # Prints after loading pdfs and chunking documents - chatbot user doesn't need to see this
        print(f"Loaded {len(docs)} PDF documents and stored {len(chunks)} chunks.")

        # print("\n--- First 5 sample chunks ---")
        # for i, chunk in enumerate(chunks[:5]):
        #     print(f"\nChunk {i + 1}")
        #     # Shows how the ID is structured within chroma (cannot be accessed usings keys)
        #     print(f"ID: {chunk["metadata"]["source"]}_{chunk["metadata"].get("section", "no_section")}_{(chunk["metadata"].get("article", "no_article"))}_{chunk["metadata"]["chunk_id"]}_{i}")
        #     print("-" * 40)
        #     print(f"Source: {chunk["metadata"]["source"]}")
        #     print(f"Section: {chunk["metadata"]["section"]}")
        #     print(f"Article: {chunk["metadata"]["article"]}")
        #     print(f"Chunk ID: {chunk["metadata"]["chunk_id"]}")
        #     print(f"Text:\n{chunk["text"]}...")

    for msg in st.session_state.messages:
        if msg["role"] != "system":
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about NFL rules:")
    if user_input and is_safe(ai_client, user_input):
        st.chat_message("user").markdown(user_input)
        response = get_bot_response(ai_client, user_input, st.session_state.messages)
        st.chat_message("assistant").markdown(response)


if __name__ == "__main__":
    main()