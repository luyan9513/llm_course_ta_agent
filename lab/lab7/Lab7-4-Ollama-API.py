from ollama import Client

# Initialize with Machine A's IP and your Bearer token
client = Client(
    host='http://144.214.54.47',
    headers={'Authorization': 'Bearer yourApiKey'}
)

try:
    response_stream = client.generate(
        model='llama3.3:is6620', 
        prompt='Please say hi to me within 5 words.', 
        stream=True
    )
    # Use a loop to catch each word as it arrives
    for chunk in response_stream:
        # 'response' contains the new word/token
        # end='' prevents a new line after every word
        # flush=True ensures the word hits your screen immediately
        print(chunk['response'], end='', flush=True)

except Exception as e:
    print(f"\nConnection Error: {e}")
