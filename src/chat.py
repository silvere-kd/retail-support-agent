import litellm
from tools import TOOLS, TOOL_FUNCTIONS
from pathlib import Path
from tools import load_db
import json

DB_PATH = Path("data/retail/db.json")

SYSTEM_PROMPT = """\
You are a customer support agent for an online retail store.
Your task is to help customers look at and manage their orders.

For any question not related to an order, politely say you can not help.
"""

def ask(messages: list[dict]) -> object:
    """Send the conversation to the model and return its reply."""
    response = litellm.completion(messages=messages,
                                  model="ollama_chat/qwen3:14b",
                                  api_base="http://host.docker.internal:11434",
                                  tools=TOOLS)

    return response.choices[0].message


if __name__ == "__main__":

    db = load_db(DB_PATH)
    customer_id = "james_li_5688"

    print('Hello! How can I help you?')
    print('type "quit" to quit the conversation!')

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    while True:  
        user_input = input("You: ")

        if user_input.lower().strip() == "quit":
            break

        messages.append(
            {"role": "user", "content": user_input})
        
        reply = ask(messages)

        if reply.tool_calls:
            # The model asked for tools: run each one
            messages.append(reply)            
            for tool_call in reply.tool_calls:
                tool_name = tool_call.function.name
                arguments = json.loads(tool_call.function.arguments)

                tool_function = TOOL_FUNCTIONS[tool_name]
                tool_result = tool_function(db, arguments["order_id"], customer_id)
                if tool_result is None:
                    tool_result = {"error": "No order with this id was found on the customer's account."}

                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": json.dumps(tool_result)})
                print(f"Tool result: {tool_result}")

            reply = ask(messages)
        messages.append({"role": "assistant", "content": reply.content})
        print(f"Assistant: {reply.content}")
