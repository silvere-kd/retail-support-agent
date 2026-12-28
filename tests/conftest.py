"""One small retail sandbox, shared by every test that needs a database."""

import json

import pytest

from store import import_orders, init_db, open_db

OWNER = "mia_garcia_4516"
STRANGER = "yusuf_rossi_9620"

# Shaped like tau2-bench's db.json, holding only the fields the import reads.
FIXTURE = {
    "users": {
        OWNER: {
            "user_id": OWNER,
            "payment_methods": {
                "credit_card_5051208": {
                    "source": "credit_card",
                    "id": "credit_card_5051208",
                },
                "gift_card_3491931": {"source": "gift_card", "balance": 54.0},
            },
        },
        STRANGER: {
            "user_id": STRANGER,
            "payment_methods": {
                "paypal_3024827": {"source": "paypal", "id": "paypal_3024827"}
            },
        },
    },
    "orders": {
        "#W1001": {
            "order_id": "#W1001",
            "user_id": OWNER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 1463.7,
                    "payment_method_id": "credit_card_5051208",
                }
            ],
        },
        "#W1002": {
            "order_id": "#W1002",
            "user_id": OWNER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 54.0,
                    "payment_method_id": "gift_card_3491931",
                }
            ],
        },
        "#W1003": {
            "order_id": "#W1003",
            "user_id": STRANGER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 20.0,
                    "payment_method_id": "paypal_3024827",
                }
            ],
        },
        # Cancelled orders carry a refund beside the payment. The refund is
        # listed first here so an import that ignores transaction_type picks
        # the wrong entry.
        "#W1004": {
            "order_id": "#W1004",
            "user_id": OWNER,
            "status": "cancelled",
            "payment_history": [
                {
                    "transaction_type": "refund",
                    "amount": 99.0,
                    "payment_method_id": "gift_card_3491931",
                },
                {
                    "transaction_type": "payment",
                    "amount": 99.0,
                    "payment_method_id": "credit_card_5051208",
                },
            ],
        },
        # A payment pointing at a method its owner does not hold.
        "#W1005": {
            "order_id": "#W1005",
            "user_id": OWNER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 10.0,
                    "payment_method_id": "paypal_3024827",
                }
            ],
        },
    },
}


@pytest.fixture
def source_file(tmp_path):
    path = tmp_path / "db.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return path


@pytest.fixture
def db_path(tmp_path, source_file):
    """A loaded sandbox on disk, closed, for tests that reopen it."""
    path = tmp_path / "sandbox.db"
    connection = open_db(path)
    init_db(connection)
    import_orders(connection, source_file)
    connection.close()
    return path


@pytest.fixture
def db(db_path):
    connection = open_db(db_path)
    yield connection
    connection.close()
