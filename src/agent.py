"""The conversation: a small LangGraph graph around the model and its tools.

A customer asks what is happening with an order. The model decides it needs to
look the order up, the application runs the lookup, and the model reads the
result and answers. This module owns that back and forth.

LangGraph decides which step runs next. It never decides whether an order may
be cancelled; that stays in workflow.py.
"""

import json
import logging
import operator
import sqlite3
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from config import Settings
from llm import (
    ConversationRejected,
    ModelMisconfigured,
    ModelReply,
    ModelUnavailable,
    ReplyTruncated,
    Transport,
    complete,
)
from loop_guard import LoopGuard
from tools import TOOLS, ToolError, ToolResult, run_tool

logger = logging.getLogger(__name__)

# Names no example order id, for the same reason tools.py does not: a small
# model copies it.
SYSTEM_PROMPT = """\
You are a customer support agent for an online retail store. The customer is \
already signed in.

You can look up the status of one of their orders with get_order_details. You \
cannot cancel, change or refund an order.

- To look up an order you need its order id. If the customer has not given \
one, ask for it. Never guess an order id.
- Only state what a lookup returned. Do not invent statuses, dates or prices.
- If a lookup returns order_not_found, say you could not find that order on \
their account and ask them to check the id.
- Answer in one or two plain sentences."""

# Fixed text. The order id came from the model, so repeating it here would let
# the model put words in the application's mouth.
NOT_FOUND_REPLY = (
    "I couldn't find that order on your account. "
    "Could you check the order number?"
)

OUT_OF_STEPS_REPLY = (
    "I'm having trouble with this one. Which order number are you asking "
    "about, and what would you like to know?"
)


class StopReason(StrEnum):
    ANSWERED = "answered"
    LOOP_DETECTED = "loop_detected"
    MAX_STEPS = "max_steps"
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_MISCONFIGURED = "model_misconfigured"
    CONVERSATION_REJECTED = "conversation_rejected"
    REPLY_TRUNCATED = "reply_truncated"


# How each model failure ends the turn: the reason, how loudly the operator
# hears about it, and what the customer reads.
MODEL_FAILURES = {
    ModelUnavailable: (
        StopReason.MODEL_UNAVAILABLE,
        logging.WARNING,
        "I'm having technical trouble right now. Please try again in a moment.",
    ),
    ModelMisconfigured: (
        StopReason.MODEL_MISCONFIGURED,
        logging.ERROR,
        "I can't help with this right now. Please contact our support team.",
    ),
    ConversationRejected: (
        StopReason.CONVERSATION_REJECTED,
        logging.WARNING,
        "I can't continue this conversation. Please start a new one.",
    ),
    ReplyTruncated: (
        StopReason.REPLY_TRUNCATED,
        logging.WARNING,
        "My answer was cut off. Could you ask about one thing at a time?",
    ),
}


class AgentState(TypedDict):
    """What the graph carries from step to step. Plain data only, so a
    checkpointer can save it."""

    # operator.add means a step returns the messages it adds, not the whole
    # conversation. The system prompt is not stored here.
    messages: Annotated[list[dict], operator.add]
    model_calls: int
    stop_reason: StopReason | None


@dataclass(frozen=True)
class TurnContext:
    """What the steps need but the conversation must not hold: a live
    connection, and an identity the model never gets to supply."""

    db: sqlite3.Connection
    customer_id: str
    settings: Settings
    transport: Transport | None
    # Counts repeats, so it must be new for every customer turn.
    guard: LoopGuard


@dataclass(frozen=True)
class TurnResult:
    reply: str
    # Pass this back, plus the customer's next message, to continue.
    history: list[dict]
    stop_reason: StopReason
    model_calls: int


def call_model(state: AgentState, runtime: Runtime[TurnContext]) -> dict:
    """Ask the model what to do next: answer, or look something up.

    A model failure ends the turn with a reply instead of raising, so the
    customer hears something and finished lookups stay in the history. Any
    other exception is a bug and still raises.
    """
    context = runtime.context
    # Counts attempts, so a call that failed is included.
    model_calls = state["model_calls"] + 1
    try:
        reply = complete(
            [{"role": "system", "content": SYSTEM_PROMPT}, *state["messages"]],
            settings=context.settings.llm,
            tools=TOOLS,
            transport=context.transport,
        )
    except tuple(MODEL_FAILURES) as error:
        reason, level, apology = MODEL_FAILURES[type(error)]
        # llm.py keeps provider text out of its errors, so this cannot log a key.
        logger.log(level, "Model failure: reason=%s detail=%s", reason.value, error)
        return {
            "messages": [{"role": "assistant", "content": apology}],
            "model_calls": model_calls,
            "stop_reason": reason,
        }
    return {
        "messages": [_assistant_message(reply)],
        "model_calls": model_calls,
        # Text beside a tool call is the model thinking aloud, not the answer.
        "stop_reason": None if reply.tool_calls else StopReason.ANSWERED,
    }


def execute_tools(state: AgentState, runtime: Runtime[TurnContext]) -> dict:
    """Run the lookups the model asked for, and end the turn if it is stuck.

    When a limit trips, the reply is written here. Asking the model to explain
    its own loop would hand control back to the part that is confused.
    """
    context = runtime.context
    messages = []
    repeated: ToolResult | None = None
    for call in state["messages"][-1]["tool_calls"]:
        if repeated:
            # Not run, but every request still gets an answer under its id.
            result = ToolResult(False, error=ToolError.SKIPPED_AFTER_LIMIT)
        else:
            result = run_tool(
                context.db,
                customer_id=context.customer_id,
                name=call["function"]["name"],
                arguments=call["function"]["arguments"],
            )
            # No order id means a garbled request. The model may correct it, so
            # only max_steps limits those.
            order_id = result.requested_order_id
            if order_id is not None and context.guard.observe(
                order_id=order_id, result=result
            ):
                repeated = result
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(result.to_payload()),
            }
        )

    # A repeat outranks running out of steps: its reply is more specific.
    if repeated:
        reason, reply = StopReason.LOOP_DETECTED, _repeated_reply(repeated)
    elif state["model_calls"] >= context.settings.agent.max_steps:
        reason, reply = StopReason.MAX_STEPS, OUT_OF_STEPS_REPLY
    else:
        return {"messages": messages}
    messages.append({"role": "assistant", "content": reply})
    return {"messages": messages, "stop_reason": reason}


def route_after_model(state: AgentState) -> str:
    return "execute_tools" if state["stop_reason"] is None else END


def route_after_tools(state: AgentState) -> str:
    return "call_model" if state["stop_reason"] is None else END


def build_graph() -> CompiledStateGraph:
    graph = StateGraph(AgentState, context_schema=TurnContext)
    graph.add_node("call_model", call_model)
    graph.add_node("execute_tools", execute_tools)
    graph.add_edge(START, "call_model")
    graph.add_conditional_edges("call_model", route_after_model, ["execute_tools", END])
    graph.add_conditional_edges("execute_tools", route_after_tools, ["call_model", END])
    return graph.compile()


# Holds no per-customer data, so one compiled graph serves every turn.
GRAPH = build_graph()


def run_turn(
    db: sqlite3.Connection,
    *,
    customer_id: str,
    messages: list[dict],
    settings: Settings,
    transport: Transport | None = None,
) -> TurnResult:
    """Run one customer turn, from their message to the agent's reply."""
    final = GRAPH.invoke(
        {"messages": messages, "model_calls": 0, "stop_reason": None},
        context=TurnContext(
            db,
            customer_id,
            settings,
            transport,
            LoopGuard(settings.agent.max_repeated_calls),
        ),
    )
    return TurnResult(
        reply=final["messages"][-1]["content"],
        history=final["messages"],
        stop_reason=final["stop_reason"],
        model_calls=final["model_calls"],
    )


def _repeated_reply(result: ToolResult) -> str:
    """What to tell the customer, using nothing the model wrote."""
    if result.ok:
        # Both values were read from the database.
        return f"Order {result.order['order_id']} is {result.order['status']}."
    return NOT_FOUND_REPLY


def _assistant_message(reply: ModelReply) -> dict:
    """The model's reply in the shape providers expect to see it sent back."""
    message: dict = {"role": "assistant", "content": reply.text}
    if reply.tool_calls:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    # litellm refuses to send Ollama a history whose arguments
                    # are not a JSON object, so one garbled call would end the
                    # turn as a 400. "{}" still earns invalid_arguments from
                    # run_tool, and the model gets to try again.
                    "arguments": call.arguments
                    if _is_json_object(call.arguments)
                    else "{}",
                },
            }
            for call in reply.tool_calls
        ]
    return message


def _is_json_object(text: object) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except (TypeError, ValueError):
        return False
