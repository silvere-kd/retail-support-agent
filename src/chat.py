import litellm

SYSTEM_PROMPT = """\
You are a customer support agent for an online retail store.
Your task is to help customers look at and manage their orders.

For any question not related to an order, politely say you can not help.
"""

def ask(messages: list[dict]) -> str:
    """Send the conversation to the model and return its reply."""
    response = litellm.completion(messages=messages,
                                  model="ollama_chat/qwen3:14b",
                                  api_base="http://host.docker.internal:11434")

    return response.choices[0].message.content


if __name__ == "__main__":

    print('Hello! How can I help you?')
    print('type "quit" to quit the conversation!')

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    
    while True:  
        user_input = input("You: ")

        if user_input.lower().strip() == "quit":
            break

        messages.append(
            {"role": "user", "content": user_input}
            )
        
        reply = ask(messages)

        # append the assistant response
        messages.append(
            {"role": "assistant", "content": reply})
        
        print(f"Assistant: {reply}")
