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

5 rules from the rulebook were extracted into individual PDFs, each of which is then semantically chunked by 'SECTION/ARTICLE' and
then embedded and stored:

- **Rule 5** - Players, Substitutes, Equipment, General Rules (6 pages)
- **Rule 8** - Forward Pass, Backward Pass, Fumble (6 pages)
- **Rule 12** - Player Conduct (8 pages)
- **Rule 14** - Penalty Enforcement (6 pages)
- **Rule 16** - Overtime (2 pages)

---

## How to Run

### 1. Set up virtual environment + install dependencies

``` 
python -m venv env
source env/bin/activate 
pip install -r requirements.txt
```

### 2. Run the pipeline file

```
streamlit run rag_pipeline.py
```

---

## Project Source Files

| File                          | Description                                                  |
|-------------------------------|--------------------------------------------------------------|
| `rag_pipeline.py`            | Main script for chunking, embedding, querying, and Streamlit UI |
| `nfl_rulebook_pdfs/`         | Folder containing source rulebook PDFs                       |
| `.chroma_persistent_db/`     | Folder created by Chroma for persistent vector storage       |
| `README.md`                  | This documentation file                                      |