from openai import OpenAI

def get_completion(client, text: str, role: str = 'user'):
    completion = client.chat.completions.create(
        model = 'gpt-4o-mini',
        messages=[
            {
                'role': role,
                'content': text
            }
        ])
    return completion.choices[0].message.content


# 5.1 Delimiters
# Write a function that takes a user input string and puts it in a prompt string using delimiters. Each group member must come up 
# with at least 1 kind of delimiter that can be used. Demonstrate this by asking the LLM to analyze the input in some way. Each group 
# member will contribute something for analysis. For example, your prompt might be something like "Analyze the sentiment of a tweet in 
# the following delimiters", but of course you'd have to specify what those delimiters are and then insert the user input between 
# the delimiters before sending it to the LLM.
delimiter_types = ['```', '###', '---']
def get_delimiters(user_input: str) -> str:
    pass


# 5.2 Specifying Output
# Write a prompt that specifies how the output should be. This output must be multi-line, in other words, asking it to 
# respond with just one or two words would be too simple. Refer to the slides for ideas. Each group member must come up 
# with a prompt/question for the LLM and a different output format.
def specify_output():
    pass


# 5.3 Checking Input
# Each group member must design a prompt in such a way that the LLM will check its input and respond with a different output 
# if the input doesn't match. For example, "That's not python code" as I did on the slides (but you have to use your own example).
def check_input():
    pass


# 5.4 Few Shot Prompting
# Develop a very specific output to see if you can get your LLM to follow that based on few-shot prompting. Again, each group 
# member must have their own idea for how to do this.


# 5.5 Summaries
# In this part of the Lab, you will prompt to summarize on a particular aspect of some product. Go to the web and find 10 reviews 
# on something, like a restaurant, and write some python code that will walk through your list of reviews and summarize them on the 
# given aspect. Aspects could include things like cleanliness, service, food quality, price, etc., for a restaurant, but please feel 
# free to expand it to be on something you might be interested in.


# 5.6 Inferring
# In this part of the lab, you can take the same reviews and infer details from the review. For example: emotions, topics, product name, 
# brand, and other such things. Try to infer at least 3 ideas from the reviews. Produce a JSON object from your inference 
# demonstrating how this works.


# 5.7 Transforming
# Assume some of your reviews are in other languages. You can "cheat" by asking your LLM to translate the text into another language and 
# just copying the text. Using the LLM, create an HTML table from the review that has columns for the source language, the english 
# translation, and the ideas you inferred from the reviews from the previous step.


# 5.8 Expanding
# Using the review, extract relevant information and produce an email from your agent regarding the review.


# 5.9 Grad Students Only
# Answer the following questions: how could you take these ideas so that you could summarize, infer, transform, and expand on 
# research papers in your area? Write code that does this.


def main():
    client = OpenAI()
    in_txt = input('Input: ')
    while (in_txt != ''):
        res = get_completion(client, in_txt)
        print(f'Response: {res}')
        in_txt = input('Input: ')


if __name__ == '__main__':
    main()