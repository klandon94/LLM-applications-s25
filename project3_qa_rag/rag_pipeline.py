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
import pandas as pd
import plotly.express as px
import fitz # Alias for PyMuPDF
import os
import re
from openai import OpenAI
from chromadb.utils import embedding_functions
from langchain.text_splitter import RecursiveCharacterTextSplitter

# ========== Setup and configuration ==========

MODEL = "gpt-4o-mini"
PDF_SOURCE = "./nfl_rulebook_pdfs"
RELEVANCE_THRESHOLD = 0.8
NUM_CHUNKS = 10

SYSTEM_PROMPT = """
You are a helpful assistant answering questions about the 2024 NFL Rulebook. Please help answer any questions related to
American Football and the NFL - specifically concerning rules and guidelines. However, the only rules that you have knowledge on are:

* Rule 5 - Players, Substitutes, Equipment, General Rules
* Rule 8 - Forward Pass, Backward Pass, Fumble
* Rule 12 - Player Conduct
* Rule 14 - Penalty Enforcement
* Rule 16 - Overtime

So questions about how fair catches work after punts or on non-player conduct, while having to do with NFL rules, are not within the
scope of the 5 rules listed above and therefore should not be answered.

If the request is deemed to be out of scope, remind the user that you are an assistant whose role is to help answer
questions about the 2024 NFL Rulebook (specifically the 5 rules above - and list them as well) and cannot answer anything unrelated.

Here are some other examples of completely or partially out-of-scope queries:

- "How many Super Bowl rings have the Kansas City Chiefs won in its team history?"
This is not considered to be in scope because it doesn't concern rules and guidelines that are outlined by the rulebook.

- "Why did Frodo and Sam simply not fly the eagles into Mordor and save themselves the trouble of walking there, and how many penalty
yards does an unsportsmanlike conduct result in?"
In this case, just answer the NFL rules related question and ignore the Lord of the Rings portion altogether. Don't speak at all on the
unrelated part and do not remind the user of your role. ONLY answer the relevant rules related question and do not include anything else
in the response.
"""

ai_client = OpenAI()
tk_encoding = tiktoken.encoding_for_model(MODEL)
chroma_client = chromadb.PersistentClient(path=".chroma_persistent_db")

openai_ef = embedding_functions.OpenAIEmbeddingFunction(
                api_key=ai_client.api_key,
                model_name="text-embedding-3-small",
                dimensions=512
            )

# Initial configuration of Streamlit UI
st.set_page_config(page_title="NFL Rulebook Q&A", layout="centered")
st.title("🏈 NFL Rulebook Q&A - A Retrieval Augmented Generation App")

# ========== Collection creation and helper functions ==========

def load_all_pdfs(folder_path: str) -> list[dict]:
    """
    Loads and extracts text from all PDF files in the specified folder. Returns a list of dictionaries 
    with 'text' and 'source' keys.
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
    Splits documents into overlapping chunks of size 750 with metadata. Takes into account SECTION/ARTICLE 
    structure and returns a list of chunk dictionaries with 'text' and 'metadata'.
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
            f"{chunk["metadata"]["source"]}_"
            f"{chunk["metadata"].get("section", "no_section")}_"
            f"{chunk["metadata"].get("article", "no_article")}_"
            f"{chunk["metadata"]["chunk_id"]}_{i}"
            for i, chunk in enumerate(chunks)
        ]
    )

# Used so streamlit can reuse the cached collection rather than re-checking for collection during every rerun
@st.cache_resource
def get_collection():
    try:
        print("Collection already exists. No data was reloaded.")
        return chroma_client.get_collection(name="nfl_rules_collection", embedding_function=openai_ef)
    except:
        collection = chroma_client.create_collection(name="nfl_rules_collection", embedding_function=openai_ef)
        docs = load_all_pdfs(PDF_SOURCE)
        chunks = chunk_documents(docs)
        add_content_to_collection(collection, chunks)

        # Prints after loading pdfs and chunking documents - user doesn't need to see this
        print(f"Loaded {len(docs)} PDF documents and stored {len(chunks)} chunks.")

        # # Debug printouts to validate chunk structure
        # print("\n--- First 3 sample chunks ---")
        # for i, chunk in enumerate(chunks[:3]):
        #     print(f"\nChunk {i + 1}")
        #     # Shows how the ID is structured within chroma (cannot be accessed usings keys)
        #     print(f"ID: {chunk["metadata"]["source"]}_{chunk["metadata"].get("section", "no_section")}_{(chunk["metadata"].get("article", "no_article"))}_{chunk["metadata"]["chunk_id"]}_{i}")
        #     print("-" * 40)
        #     print(f"Source: {chunk["metadata"]["source"]}")
        #     print(f"Section: {chunk["metadata"]["section"]}")
        #     print(f"Article: {chunk["metadata"]["article"]}")
        #     print(f"Chunk ID: {chunk["metadata"]["chunk_id"]}")
        #     print(f"Text:\n{chunk["text"]}...")
        return collection

with st.spinner("Creating collection and embedding documents..."):
    collection = get_collection()

# ========== LLM related helper functions ==========

def is_safe(client, user_input: str) -> bool:
    """
    Calls Moderation API to determine whether user_input should be flagged as inappropriate.
    """
    try:
        response = client.moderations.create(input=user_input, model="omni-moderation-latest")
        result = response.results[0]

        if result.flagged:
            # Filters and displays only the categories which are flagged True
            flagged_categories = [category for category, flagged in dict(result.categories).items() if flagged]
            st.warning("Input flagged as unsafe. Please try again.\n" + f"Categories flagged: {", ".join(flagged_categories)}")
            return False
        else:
            return True

    except Exception as e:
        print(f"Moderation API error: {e}")
        return False

def build_prompt(context_chunks: list[str], query: str) -> str:
    """
    Constructs a prompt using retrieved context and the user query
    """
    context = "\n\n".join(context_chunks)
    return f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuery:\n{query}"

def get_llm_response(prompt: str, conv_history: list) -> str:
    """
    Sends RAG prompt to OpenAI LLM and returns the assistant's reply, incorporating
    with the previous chat history as well.
    """
    try:
        with st.spinner("Generating response..."):
            full_context = conv_history + [{"role": "user", "content": prompt}]
            response = ai_client.chat.completions.create(
                model=MODEL,
                messages=full_context,
                temperature=0.3  # Keep temperature low because we are priortizing accuracy over creativity
            )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"

def retrieve_chunks(query: str, k: int = NUM_CHUNKS, threshold: float = RELEVANCE_THRESHOLD):
    """
    Queries Chroma to retrieve the top-k most similar chunks and determines if any are below the relevance threshold.
    """
    results = collection.query(query_texts=[query], n_results=k, include=["documents", "metadatas", "distances"])
    retrieved_chunks = []
    distances = results["distances"][0]
    is_relevant = any(d < threshold for d in distances)

    for i in range(len(results["documents"][0])):
        retrieved_chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i]
        })

    return retrieved_chunks, distances, is_relevant


def main():
    """
    Main Streamlit app that handles UI, vector search, prompting, and response rendering.
    Also handles the creation of the Chroma persistent vector DB collection
    """
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    for msg in st.session_state.messages:
        if msg["role"] != "system":
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about NFL rules:")

    if user_input and is_safe(ai_client, user_input):
        st.chat_message("user").markdown(user_input)

        # Retrieves relevant chunks, builds RAG prompt from context within retrieved chunks
        retrieved_chunks, distances, is_relevant = retrieve_chunks(user_input)
        context = [chunk["text"] for chunk in retrieved_chunks]
        augmented_prompt = build_prompt(context, user_input)

        # Obtains LLM response and updates session memory
        model_response = get_llm_response(augmented_prompt, st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.messages.append({"role": "assistant", "content": model_response})

        st.chat_message("assistant").markdown(model_response)

        # Only display the retrieved chunks if any meet the relevance threshold
        if is_relevant:
            with st.expander("View source chunks used for this response:"):
                for i, chunk in enumerate(retrieved_chunks):
                    st.markdown(f"**Chunk {i+1}** -- Chunk ID: `{chunk["metadata"]["chunk_id"]}`")
                    st.markdown(f"*Source: {chunk["metadata"]["source"]}*")
                    st.markdown(f"*Segment: {chunk["metadata"]["section"]}, {chunk["metadata"]["article"].rstrip(".")}*")
                    st.markdown(chunk["text"] + "…")

            # Visualizes distance scores with Plotly
            df_chunks = pd.DataFrame([
                {
                    "source": chunk["metadata"]["source"],
                    "section": f"{chunk["metadata"]["section"]}, {chunk["metadata"]["article"].rstrip(".")}",
                    "preview": chunk["text"][:100].replace("\n", " ") + "...",
                    "distance": distances[i],
                }
                for i, chunk in enumerate(retrieved_chunks)
            ])

            df_chunks = df_chunks.sort_values(by="distance").reset_index(drop=True)
            df_chunks["rank"] = df_chunks.index + 1
            df_chunks["chunk_label"] = [
                f"{chunk['metadata']['source'].split('_')[0].upper()}"
                f" ({chunk['metadata']['section']}, {chunk['metadata']['article'].rstrip('.')}, ID {chunk['metadata']['chunk_id']})"
                for chunk in retrieved_chunks
            ]

            fig = px.bar(
                df_chunks,
                x="rank",
                y="distance",
                hover_data={"source": True, "preview": True, "distance": ':.6rf'},
                labels={"rank": "Chunk Num", "distance": "Similarity Distance"},
                title="Similarity Distance of Retrieved Chunks"
            )
            # Set xaxis_type to category to show all the chunk numbers rather than optimize labeling
            fig.update_layout(xaxis_type="category", hoverlabel_align="left")
            st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()