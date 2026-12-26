import json

import pytest

from store import import_orders, init_db, open_db
from test_store import FIXTURE, OWNER, STRANGER  # noqa: F401
from tools import GET_ORDER_DETAILS, TOOLS, ToolError, ToolResult, run_tool

OWNED = "#W1001"
THEIRS = "#W1003"   # belongs to STRANGER
MISSING = "#W9999"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "db.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    connection = open_db(tmp_path / "sandbox.db")
    init_db(connection)
    import_orders(connection, path)
    yield connection
    connection.close()


def call(db, arguments, name="get_order_details", customer_id=OWNER):
    return run_tool(db, customer_id=customer_id, name=name, arguments=arguments)


def test_an_owned_order_returns_its_id_and_status(db):
    result = call(db, {"order_id": OWNED})
    assert result == ToolResult(True, order={"order_id": OWNED, "status": "pending"})


def test_the_payload_exposes_nothing_but_the_id_and_status(db):
    payload = call(db, {"order_id": OWNED}).to_payload()
    # The payment source and the customer id must not reach the model.
    assert payload == {"ok": True, "order": {"order_id": OWNED, "status": "pending"}}


def test_arguments_arrive_as_a_json_string_from_litellm(db):
    assert call(db, json.dumps({"order_id": OWNED})).ok is True


def test_a_missing_order_and_another_customers_order_look_identical(db):
    missing = call(db, {"order_id": MISSING})
    theirs = call(db, {"order_id": THEIRS})
    assert missing == theirs
    assert missing.to_payload() == {"ok": False, "error": "order_not_found"}


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"order_id": ""},
        {"order_id": "   "},
        {"order_id": None},
        {"order_id": 1001},
        {"order_id": OWNED, "limit": 5},
        # A model trying to act as somebody else.
        {"order_id": OWNED, "customer_id": STRANGER},
        {"customer_id": STRANGER},
        "not json at all",
        "[]",
        # json.loads accepts a lone surrogate; SQLite cannot encode one.
        '{"order_id": "\\ud800"}',
        '{"order_id": "#W1001\\udfff"}',
        None,
        42,
    ],
)
def test_malformed_arguments_are_refused(db, arguments):
    result = call(db, arguments)
    assert result == ToolResult(False, error=ToolError.INVALID_ARGUMENTS)


def test_an_injected_customer_id_cannot_reach_another_account(db):
    # Even naming the owner explicitly is refused: the session decides, not
    # the model.
    assert call(db, {"order_id": THEIRS, "customer_id": STRANGER}).error is (
        ToolError.INVALID_ARGUMENTS
    )


def test_the_session_customer_decides_whose_orders_are_visible(db):
    assert call(db, {"order_id": THEIRS}, customer_id=STRANGER).ok is True
    assert call(db, {"order_id": THEIRS}, customer_id=OWNER).ok is False


@pytest.mark.parametrize(
    "name",
    [
        # The exact miss a local model produced: a real tool name, one word off.
        "find_user_by_email",
        "get_order",
        "cancel_pending_order",
        "",
        "GET_ORDER_DETAILS",
    ],
)
def test_an_unknown_tool_name_is_recoverable(db, name):
    result = call(db, {"order_id": OWNED}, name=name)
    assert result == ToolResult(False, error=ToolError.UNKNOWN_TOOL)
    assert result.to_payload() == {"ok": False, "error": "unknown_tool"}


def test_the_tool_definition_matches_what_run_tool_dispatches(db):
    name = GET_ORDER_DETAILS["function"]["name"]
    assert call(db, {"order_id": OWNED}, name=name).ok is True
    assert TOOLS == [GET_ORDER_DETAILS]


def test_the_definition_offers_no_example_order_id_to_copy():
    # A model handed a placeholder id calls it verbatim, then retries it.
    text = json.dumps(GET_ORDER_DETAILS)
    assert "#W" not in text


def test_the_definition_asks_only_for_an_order_id():
    parameters = GET_ORDER_DETAILS["function"]["parameters"]
    assert set(parameters["properties"]) == {"order_id"}
    assert parameters["required"] == ["order_id"]
    assert parameters["additionalProperties"] is False


def test_no_tool_can_write():
    # The model's whole surface is read-only. A write tool appearing here
    # should fail loudly rather than quietly widen what the model may do.
    assert [t["function"]["name"] for t in TOOLS] == ["get_order_details"]
