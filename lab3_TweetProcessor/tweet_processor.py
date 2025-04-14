'''
File: tweet_processor.py
Author: Kenny Landon
Date: Apr 7 2025

Python module to handle the processing of tweets. Generally, we use either process_tweet or process_tweets.
'''

import re
import json
import string
import random
from nltk.tokenize import TweetTokenizer
from nltk.stem import PorterStemmer 


def load_tweets(filename: str) -> list[str]:
  '''
  Read a json file and returns a list of strings representing the tweets.

  Parameters:
  filename -- the name of the json file to read, this assumes that
  each line of the file is a complete json object that's a tweet
  '''
  tweets = []
  # read the file line by line and use json.loads to read it in
  # note that the json object will have a .text field which is the 
  # actual content of the tweet--and what we want to return 

  with open(filename, 'r') as file:
      for tweet in file:
          tweets.append(json.loads(tweet)['text'])

  return tweets


def cleanup_tweet(tweet : str) -> str:
  '''
  Walk through a tweet and remove:
    1) the text RT at the start of a tweet is removed (this is an old way that 'retweet' was indicated); 
    2) URLs are removed, which begin with http:// or https://, and have some domain name; and 
    3) the hash of a hash-tag.
    
  Parameters:
    tweets -- the list of tweets, which is a list of strings

  Return:
    This function doesn't return anything but modifies the tweets in place.
  '''
  # 1) gets rid of retweets using a regular expression--hint: use re.sub
  cleaned_tweet = re.sub(r'^RT', '', tweet)

  # 2) gets rid of http://<domain name> and https://<domain name>, for
  # example, the tweet "Go to https://www.du.edu" would return just "Go to "
  cleaned_tweet = re.sub(r'https?://\S+', '', cleaned_tweet)

  # 3) removes all hashtags
  cleaned_tweet = re.sub(r'#', '', cleaned_tweet)

  return cleaned_tweet.strip()


def tokenize_tweet(tweet : str, tokenizer : TweetTokenizer) -> list[str]:
  '''
  Converts a tweets to a list of tokens, each a string

  Paramters:
  tweet -- a string representing the tweet

  Returns:
  A list of tokens, where each element is a string
  '''
  return tokenizer.tokenize(tweet)


def remove_stopwords_and_punctuation(tweet_toks : list[str], 
                                     stopwords : list[str], 
                                     punctuation : list[str]) -> list[str]:
  '''
  Take a list of strings and return a list with the stop words and punctuation removed from it.

  Parameters:
    tweet -- a list of tokens, each a string
    stopwords -- a list of stopwords
    punctuation -- a list of punctuation
  '''
  newtweet_toks = []
  # walk through the tokens in the tweet and remove any that are
  # stopwords or punctuation from the list of tokens. Force it to be lowercase
  # to account for the uppercase versions of the stopwords, and checks for an absence
  # of any punctuation in the word (e.g. ':)' would fail with only punctuation chars)
  for tok in tweet_toks:
    stripped_punctuation_str = re.sub(rf'[{re.escape(punctuation)}]', '', tok)
    if stripped_punctuation_str and stripped_punctuation_str.lower() not in stopwords:
      newtweet_toks.append(stripped_punctuation_str)

  return newtweet_toks


def stem_tweet(tweet_toks : list[str], stemmer : PorterStemmer) -> list[str]:
  '''
  Take a list of tweet tokens and stem each token, which will replace
  a word with its stem (and possibly just keep it if we can't stem it)

  Paramters:
    tweet_toks -- a list of tweet tokens
    stemmer -- a PorterStemmer object for stemming
  '''
  stemmed_toks = []

  # walks through the list of tokens passed in and stem them using
  # the stemmer parameter (note, there is a stem function on it)
  for tok in tweet_toks:
      stemmed_toks.append(stemmer.stem(tok))

  return stemmed_toks


def parse_stopwords(filename : str) -> list[str]:
  '''
  Reads a txt file and returns a list of strings representing stopwords

  Parameters:
  filename -- the name of the txt file to read
  '''
  stopwords = []
  with open(filename, 'r') as file:
    for word in file.readlines():
        stopwords.append(word.strip())

  return stopwords


def process_tweets(pos_name : str, neg_name : str, stopwords_name : str) -> tuple[(list[str], list[str], list[str], list[str], list[str])] :
    '''
    process_tweets takes three arguments that are file names of
    positive tweets, negative tweets, and stopwords. It then cleans
    up the tweets by removing stop words, lowercasing, tokenizing
    and stemming the words in the tweets.

    Parameters:
    pos_name -- the file name of the positive tweet set
    neg_name -- the file name of the negative tweet set
    stopwords_name -- the file name of the stopwords list

    Returns:
    Three values, a list of strings of the positive tweets, a list of strings
    of the negative tweets, and a list of strings of the stopwords 
    '''
    # read our stopwords
    stopwords = parse_stopwords(stopwords_name)
    
    # read the samples as json files and get the list of 
    # positive and negative tweets from each file
    pos_tweets = load_tweets(pos_name)
    neg_tweets = load_tweets(neg_name)

    # now create a tokenizer and porter stemmer so we can reuse 
    # each function call when calling process tweets
    tokenizer = TweetTokenizer(preserve_case = False, 
                               strip_handles = True,
                               reduce_len=True)
    stemmer = PorterStemmer()

    # processes each tweet and create a new list of processed positive and negative tweets
    processed_pos_tweets = [process_tweet(tweet, stopwords=stopwords, tokenizer=tokenizer, stemmer=stemmer) for tweet in pos_tweets]
    processed_neg_tweets = [process_tweet(tweet, stopwords=stopwords, tokenizer=tokenizer, stemmer=stemmer) for tweet in neg_tweets]
    
    # now return the processed tweets and any used stopwords
    return processed_pos_tweets, processed_neg_tweets, stopwords, pos_tweets, neg_tweets


def process_tweet(tweet : str, 
                  stopwords: list[str],
                  punctuation = string.punctuation,
                  tokenizer = TweetTokenizer(preserve_case = False, 
                                             strip_handles = True,
                                             reduce_len=True),
                  stemmer = PorterStemmer()) -> list[str]:
  '''
  Processes an individual tweet, returning its stemmed version.

  Parameters: 
    tweet -- a string representing the tweet
    tokenizer -- A tokenizer object with type TweetTokenizer. We default
      to preserving case (so that all words are converted to lowercase),
      stripping handles, and reducing the length of the tweet. Reducing
      the length means that any characters repeated more than 3 times will
      be reduced to 3 characters. So Hiiiiii would be Hiii. 
    stemmer -- a stemmer object that takes a string and returns its stem,
      if there is one, or the same string back otherwise. The default is
      the PorterStemmer from nltk. The object requires a stem method that
      takes a string and returns the stem of the string.

  Return: a list of tokens that have been processed
  '''
  # first cleanup the tweet
  cleaned_tweet = cleanup_tweet(tweet)

  # then tokenize
  tokens = tokenize_tweet(cleaned_tweet, tokenizer)

  # then remove stopwords and punctuation
  cleaned_tokens = remove_stopwords_and_punctuation(tokens, stopwords, punctuation)

  # finally stem the tweet
  stems = stem_tweet(cleaned_tokens, stemmer)

  # and return the result
  return stems


def test_tweet_processing():

  tweets = ["I am happy", "I am sad", "RT: Hi there", "Hi #happy #sad! :)", "You should go to DU: https://www.du.edu!", "@AwesomeAngel40 Congratulations :-) x"]
  stopwords = parse_stopwords('english_stopwords.txt')

  cleaned = cleanup_tweet(tweets[5])
  print(cleaned)
  tokens = tokenize_tweet(cleaned, TweetTokenizer())
  print(tokens)
  print(remove_stopwords_and_punctuation(tokens, stopwords, string.punctuation))

  for tweet in tweets:
    print(f'processing {tweet}: {process_tweet(tweet, stopwords)}')

  # try processing all of the positive and negative tweets now!
  print(f'\nprocessing all of the tweets now...')
  proc_pos_tweets, proc_neg_tweets, stopwords, pos_tweets, neg_tweets = process_tweets('positive_tweets.json', 'negative_tweets.json', 'english_stopwords.txt')
  print(f'done!\n')

  for _ in range(3):
    rpos = random.randint(0, len(proc_pos_tweets) - 1)
    rneg = random.randint(0, len(proc_neg_tweets) - 1)
    print(f'random positive tweet: {proc_pos_tweets[rpos]} from {pos_tweets[rpos]}')
    print(f'random negative tweet: {proc_neg_tweets[rneg]} from {neg_tweets[rneg]}')
    print(f'random stopword: {stopwords[random.randint(0, len(stopwords) - 1)]}')
    print('\n')


def main():
  test_tweet_processing()

if __name__ == '__main__':
  main()