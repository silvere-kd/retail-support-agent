from typing import TypedDict
from chat import ask
import json
from tools import load_db, TOOL_FUNCTIONS
from pathlib import Path


class AgentState(TypedDict):
    messages: list[dict]
    model_calls: int

initial_state : AgentState = {
    "messages": [
        {"role": "system", "content": "You are a customer support agent."},
        {"role": "user", "content": "What's the status of order #W2611340?"}
    ],
    "model_calls": 0,
}


def call_model(state: AgentState) -> AgentState:
    model_calls = state["model_calls"]

    reply = ask(state["messages"])
    messages = state["messages"] + [reply.model_dump(
        include={"role", "content", "tool_calls"},
        exclude_none=True
    )]

    model_calls += 1

    return {"messages": messages, "model_calls": model_calls}


def execute_tools(state: AgentState, db: dict, customer_id: str) -> AgentState:
    tool_calls = state["messages"][-1]["tool_calls"]
    tool_messages = []

    for tool in tool_calls:
        tool_name = tool["function"]["name"]
        tool_arguments = json.loads(tool["function"]["arguments"])
        tool_result = TOOL_FUNCTIONS[tool_name](db, tool_arguments["order_id"], customer_id)
        if tool_result is None:
            tool_result = {"error": "No order with this id was found on the customer's account."}

        tool_messages.append({"role": "tool", "tool_call_id": tool["id"], "content": json.dumps(tool_result)})

    return {"messages": state["messages"] + tool_messages, 
            "model_calls":state["model_calls"]} 

def route_after_model(state: AgentState) -> str:
    if state["messages"][-1].get("tool_calls"):
        return "execute_tools"
    return "end"

if __name__ == "__main__":
    DB_PATH = Path("data/retail/db.json")
    db = load_db(DB_PATH)
    customer_id = "james_li_5688"

    model_call_state = call_model(initial_state)
    tool_call_state = execute_tools(model_call_state, db, customer_id)
    final_state = call_model(tool_call_state)

    print(initial_state)
    print("--- "*10)
    print(model_call_state)
    print("--- "*10)
    print(tool_call_state)
    print("--- "*10)
    print(final_state)

    