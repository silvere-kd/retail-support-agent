import pytest

from loop_guard import LoopGuard
from tools import ToolError, ToolResult

MISSING = ToolResult(False, error=ToolError.ORDER_NOT_FOUND)
INVALID = ToolResult(False, error=ToolError.INVALID_ARGUMENTS)


def found(order_id, status):
    return ToolResult(True, order={"order_id": order_id, "status": status})


def test_the_same_missing_order_twice_stops_the_agent():
    guard = LoopGuard()
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is True


def test_two_different_missing_orders_are_not_a_loop():
    # The customer gave a second number. That is progress, not repetition.
    guard = LoopGuard()
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W5678", result=MISSING) is False


def test_a_changed_status_counts_as_new_information():
    guard = LoopGuard()
    assert guard.observe(order_id="#W1234", result=found("#W1234", "pending")) is False
    assert guard.observe(order_id="#W1234", result=found("#W1234", "cancelled")) is False


def test_the_same_order_and_status_twice_stops_the_agent():
    guard = LoopGuard()
    assert guard.observe(order_id="#W1234", result=found("#W1234", "pending")) is False
    assert guard.observe(order_id="#W1234", result=found("#W1234", "pending")) is True


def test_a_new_customer_reply_starts_counting_again():
    first_turn = LoopGuard()
    first_turn.observe(order_id="#W1234", result=MISSING)
    assert first_turn.observe(order_id="#W1234", result=MISSING) is True

    # agent.py builds a fresh guard when the customer replies.
    second_turn = LoopGuard()
    assert second_turn.observe(order_id="#W1234", result=MISSING) is False


def test_a_higher_limit_allows_more_tries():
    guard = LoopGuard(max_repeated_calls=3)
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is True


def test_a_limit_of_one_stops_after_a_single_lookup():
    assert LoopGuard(max_repeated_calls=1).observe(
        order_id="#W1234", result=MISSING
    ) is True


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_is_rejected(limit):
    with pytest.raises(ValueError, match="at least 1"):
        LoopGuard(max_repeated_calls=limit)


def test_the_count_resets_when_the_agent_looks_elsewhere_and_returns():
    # #W1234, #W1234, #W5678, #W1234, #W1234
    guard = LoopGuard()
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is True
    assert guard.observe(order_id="#W5678", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=MISSING) is True


def test_different_failures_on_one_order_are_not_a_loop():
    # order_not_found then invalid_arguments means something changed.
    guard = LoopGuard()
    assert guard.observe(order_id="#W1234", result=MISSING) is False
    assert guard.observe(order_id="#W1234", result=INVALID) is False


def test_a_result_with_no_status_does_not_raise_inside_the_loop():
    guard = LoopGuard()
    malformed = ToolResult(True, order=None)
    assert guard.observe(order_id="#W1234", result=malformed) is False
    assert guard.observe(order_id="#W1234", result=malformed) is True


def test_two_guards_do_not_share_state():
    one, two = LoopGuard(), LoopGuard()
    one.observe(order_id="#W1234", result=MISSING)
    assert two.observe(order_id="#W1234", result=MISSING) is False
