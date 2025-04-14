from openai import OpenAI

MODEL = 'gpt-4o-mini'

def get_completion(client, text: str, role: str = 'user'):
    completion = client.chat.completions.create(
        model = MODEL,
        messages=[
            {
                'role': role,
                'content': text
            }
        ])
    return completion.choices[0].message.content


def main():
    client = OpenAI()

    in_txt = input('Input: ')

    while (in_txt != ''):
        res = get_completion(client, in_txt)
        print(f'Response: {res}')
        in_txt = input('Input: ')


if __name__ == '__main__':
    main()