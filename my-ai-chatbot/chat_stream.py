import ollama

stream = ollama.chat(
    model='gemma3:4b', messages=[
    {"role": "system", "content": "You are a helpful assistant.Provide detailed and thoughtful explanations to the user's queries."},
    {"role": "user", "content": "Explain Loadbalcers both layyer4 and layer7 in simple terms?"}
], 
stream=True)

for chunk in stream:
    print(chunk['message']['content'], end='', flush=True)

print()  # Print a newline after the streaming response is complete    