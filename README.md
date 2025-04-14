# Landon-llm-apps-s25
This repository coincides with the labs and projects from COMP 3703 - Topics in Artificial Intelligence: Large Language Models.

### Virtual Environment instructions
The labs in this repository require the use of a virtual environment to be activated. In order to activate and install the proper
requirements for the corresponding lab:

1) source env/bin/activate
2) pip install -r << insert Lab repo here >>/requirements.txt
<br>

## LLMs Lab 03 - Tweet Processing
Author: Kenny Landon

### Description
This project is designed for preprocessing tweets in preparation for natural language processing (NLP) tasks using large language models (LLMs). It supports a full tweet-cleaning pipeline, including:

- Removing retweet indicators, URLs, and hastags
- Tokenizing tweets using `TweetTokenizer` from NLTK
- Removing stopwords and punctuation
- Stemming tokens with `PorterStemmer`

In order to execute the processor, run the tweet_processor.py script.
<br>
<br>

## LLMs Lab 04 - Prompting with Clear and Precise Instructions
Author: Kenny Landon

### Objectives

- Prompt your LLM using clear and concise instructions
- Use the ChatGPT API to access the LLM with python
- Use delimiters in your prompts to make it clear to the LLM what you need it to analyze
- Use instructions that specify to the LLM how it should output its answer
- Ensure the LLM checks its input before responding and responds in a proper way
- Use few-shot prompting to have the LLM behave as expected

In order to execute the prompter, run the prompter.py script.
<br>
<br>