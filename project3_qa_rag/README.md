# Project 3 - NFL Rulebook Q&A (RAG App)

**Author:** Kenny Landon  
**Date:** May 16 2025  

---

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system that allows users to ask natural language questions about the 2024 NFL Rulebook. It uses the following architecture:

- **OpenAI GPT-4o-mini** for embeddings and answer generation
- **ChromaDB** for vector storage and similarity search
- **Streamlit** for the user interface
- **Plotly** for visualizing chunk relevance

The rulebook is semantically chunked by `SECTION` and `ARTICLE`, then embedded and stored for fast retrieval and question answering.

---

## How to Run

### 1. Set up environment

In order to activate and install the proper requirements for this project:

1) source env/bin/activate
2) pip install -r requirements.txt

---

## Project Source Files

| File                          | Description                                                  |
|-------------------------------|--------------------------------------------------------------|
| `rag_pipeline.py`            | Main script for chunking, embedding, querying, and Streamlit UI |
| `nfl_rulebook_pdfs/`         | Folder containing source rulebook PDFs                       |
| `.chroma_persistent_db/`     | Folder created by Chroma for persistent vector storage       |
| `README.md`                  | This documentation file                                      |