from typing import TypedDict
from chat import ask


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

if __name__ == "__main__":
    updated_state = call_model(initial_state)

    print(initial_state)
    print("--- "*10)
    print(updated_state)

    