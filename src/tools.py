"""The read-only tool surface the model is allowed to call.

Nothing here writes. Cancellation runs through workflow.py, which the
application calls after the customer confirms, never the model.

Every failure is a value, not an exception: a model that names a tool wrongly
or sends malformed arguments gets an error it can read and recover from.
"""

import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from store import get_order_for_customer


class ToolError(StrEnum):
    ORDER_NOT_FOUND = "order_not_found"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    # Set by agent.py, never by run_tool: the lookup was not attempted.
    SKIPPED_AFTER_LIMIT = "skipped_after_limit"


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    order: dict[str, str] | None = None
    error: ToolError | None = None
    # What the model asked for, as opposed to order["order_id"], which is what
    # the database returned. Set on a miss too, so the loop guard can tell two
    # missing orders apart. Stays out of to_payload.
    requested_order_id: str | None = None

    def to_payload(self) -> dict[str, object]:
        """The JSON object handed back to the model."""
        if self.ok:
            return {"ok": True, "order": self.order}
        return {"ok": False, "error": self.error.value}


# Deliberately carries no example order id. A model handed one in a description
# will call it verbatim and then retry it, which is how a 14B spent eight
# consecutive calls on an order that never existed.
GET_ORDER_DETAILS = {
    "type": "function",
    "function": {
        "name": "get_order_details",
        "description": (
            "Look up one order belonging to the signed-in customer. "
            "Ask the customer for the order id if you do not have it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order id exactly as the customer gave it.",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}

TOOLS = [GET_ORDER_DETAILS]


def run_tool(
    db: sqlite3.Connection,
    *,
    customer_id: str,
    name: str,
    arguments: object,
) -> ToolResult:
    """Run one model-requested tool against the signed-in customer's data."""
    if name != GET_ORDER_DETAILS["function"]["name"]:
        return ToolResult(False, error=ToolError.UNKNOWN_TOOL)

    order_id = _order_id(arguments)
    if order_id is None:
        return ToolResult(False, error=ToolError.INVALID_ARGUMENTS)

    # customer_id comes from the session, never from the model, so a missing
    # order and another customer's order are the same answer.
    order = get_order_for_customer(db, order_id=order_id, customer_id=customer_id)
    if order is None:
        return ToolResult(
            False, error=ToolError.ORDER_NOT_FOUND, requested_order_id=order_id
        )

    # Only what the conversation needs. The payment source stays out of the
    # model's context: workflow.py reads it when it assesses eligibility.
    return ToolResult(
        True,
        order={"order_id": order.order_id, "status": order.status},
        requested_order_id=order_id,
    )


def _order_id(arguments: object) -> str | None:
    """Pull a usable order id out of whatever the model sent, or None."""
    # litellm hands back function arguments as a JSON string.
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None

    if not isinstance(arguments, dict):
        return None
    # Exact key set, so an injected customer_id is refused rather than ignored.
    if set(arguments) != {"order_id"}:
        return None

    order_id = arguments["order_id"]
    if not isinstance(order_id, str) or not order_id.strip():
        return None
    try:
        # json.loads accepts lone surrogates, which SQLite cannot encode. Left
        # through, the driver raises mid-call and breaks the agent loop, so a
        # tool that only returns errors would suddenly throw one.
        order_id.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return order_id
