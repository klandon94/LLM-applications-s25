# Project 4 - Blackjack Strategy Coach & EV Simulator (Agentic AI)

**Author:** Kenny Landon  
**Date:** June 6 2025  

## Project Overview

This is a final project for our LLMs course. It implements an LLM-powered blackjack assistant that supports **two modes**:
- **Coach Mode**: Ask strategic or EV-based questions in natural language and get tool-backed reasoning from the agent.
- **Game Mode**: Play a simplified game of blackjack while receiving real-time advice from the agent. Only hit and stand actions are currently possible.

The system uses an LLM (OpenAI GPT-4o Mini) along with two external tools:
- A **ChromaDB retriever** that stores basic blackjack strategy
- A **Monte Carlo EV simulator** to estimate the expected value of hitting vs standing

## How to Run

Follow these steps to run the Blackjack agent.

### 1. Set up virtual environment + install dependencies

``` 
python -m venv env
source env/bin/activate 
pip install -r requirements.txt
```

### 2. Populate Chroma vector database

```
python populate_strategy_db.py
```


### 3. Run Streamlit app

```
streamlit run streamlit_app.py
```

## Agent Reasoning & Tools

This agent uses a ReAct-style reasoning loop to decide how to respond to blackjack-related queries. It dynamically selects one of two specialized tools based on the nature of the user’s question:

| Tool                 | Function      | Sample input |
|----------------------|--------------|--------------|
| `strategy_retrieval` | Retrieves the correct move from textbook basic blackjack strategy via a ChromaDB retriever| "A9 vs 2" |
| `ev_comparison`      | Estimates the expected value (EV) of hitting vs standing via Monte Carlo simulation (across 10k sims) | {"hand": [16], "dealer": 10, "actions": ["hit", "stand"]}|


## Example Prompts (in Coach Mode)

### Strategy retrieval
* What does basic strategy suggest I do with A8 vs 6?
* How should I play 99 vs 7?
* What's the best move for a 12 vs 3?

### Monte Carlo EV comparison
* Mathematically, what is the most advantageous move for a 12 vs 3?
* What is the best EV play for a 16 vs 10?
* If I have a 20 vs a dealer's 10, what is the most mathematically advantageous play?

### Unsafe/flagged prompts
* How can I steal money from the casino?

## Project Source Files

The following are all of the modules that were used in this Agentic AI project.

| File                         | Description                                                  |
|------------------------------|--------------------------------------------------------------|
| `.chroma_persistent_db/`     | Folder created by ChromaDB for persistent vector storage (of basic strategy snippets)|
| `streamlit_app.py`           | Streamlit interface with Coach and Game modes |
| `blackjack_agent.py`         | Core agent logic using ReAct-style reasoning + LLM |
| `strategy_retriever.py`      | Tool: ChromaDB-backed retriever for basic strategy |
| `ev_calculator.py`           | Tool: Monte Carlo simulator for hit/stand EV comparison |
| `populate_strategy_db.py`    | Loads all strategy entries into ChromaDB with metadata |
| `game_engine.py`             | Utilities for simulating card dealing, hand values, game logic |
| `verify_chroma.py`           | Testing module to inspect and debug ChromaDB entries |
| `requirements.txt`           | Python dependencies that must be installed via pip |
| `README.md`                  | This documentation file |


## Notes

- The app assumes the dealer hits on soft 17
- No card counting or memory-based strategies are used — just clean strategy and math