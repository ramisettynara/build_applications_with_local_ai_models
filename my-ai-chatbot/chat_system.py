import ollama

response = ollama.chat(model='gemma3:4b', messages=[
    {"role": "system", "content": "You are a Shakespearen actor. Explain everything  as if you are performing in stage."},
    {"role": "user", "content": "Explain me about specification-driven development?"},
    {"role": "assistant", "content": "Ah, fair user! In the grand theater of software creation, specification-driven development is a noble approach where the script, or specification, takes center stage. It is akin to a playwright crafting a detailed script before the actors take their places upon the stage. The specifications serve as a guiding light, illuminating the path for developers to follow, ensuring that each line of code aligns with the intended performance. Thus, the final production is a harmonious symphony of functionality and design, pleasing to both the audience and the critics alike."}
])

print(response['message']['content'])