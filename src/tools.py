from pathlib import Path
import json


def load_db(path: Path) -> dict[str, dict]:
    return json.loads(path.read_text(encoding="utf-8"))
    

def get_order_status(db: dict, order_id: str, user_id: str) -> dict[str, str] | None:
    orders = db["orders"]

    order_id, user_id = order_id.strip(), user_id.strip()
    if not order_id or not user_id:
        return None

    requested_order = orders.get(order_id)
    if requested_order is None or requested_order["user_id"] != user_id:
        return None

    return {"order_id": order_id, "status": requested_order["status"]}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": ("Get the current status of one of the customer's orders. "
                            "Returns only the order id and its status. "
                            "If the customer has not given an order id, ask for it."),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order id provided by the customer."
                    }
                },
                "required": ["order_id"]
            },
        },
    },
]


