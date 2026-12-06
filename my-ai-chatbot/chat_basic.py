import ollama 

response = ollama.chat(model='gemma3:4b', messages=[
    {"role": "user", "content": "Explain me about ontologies in AI?"}    
],
)
print(response['message']['content'])
