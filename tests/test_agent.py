import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import NOT_FOUND_REPLY, OUT_OF_STEPS_REPLY, StopReason, run_turn
from config import AgentSettings, load_config
from conftest import OWNER
from tools import TOOLS

PENDING = "#W1001"
MISSING = "#W9999"
ALSO_MISSING = "#W8888"
CANCELLED = "#W1004"
SOMEONE_ELSES = "#W1003"


def says(text, *lookups):
    """A model reply: some text, and any (id, arguments) lookups it asks for."""
    calls = [
        SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name="get_order_details", arguments=arguments),
        )
        for call_id, arguments in lookups
    ]
    message = SimpleNamespace(content=text, tool_calls=calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def order(order_id):
    return json.dumps({"order_id": order_id})


class ScriptedModel:
    """Gives fixed replies in order and keeps every request it was sent."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.requests = []

    def __call__(self, **request):
        self.requests.append(request)
        return self._replies.pop(0)


@pytest.fixture
def ask(db):
    shipped = load_config(Path(__file__).resolve().parent.parent / "config.yaml")

    def ask(text, model, history=(), max_steps=20, max_repeated_calls=2):
        # Set here, so changing config.yaml does not break the tests.
        settings = shipped.model_copy(
            update={
                "agent": AgentSettings(
                    max_steps=max_steps, max_repeated_calls=max_repeated_calls
                )
            }
        )
        return run_turn(
            db,
            customer_id=OWNER,
            messages=[*history, {"role": "user", "content": text}],
            settings=settings,
            transport=model,
        )

    return ask


@pytest.fixture
def queries(db):
    """Every read of the orders table, so a test can count real lookups."""
    seen = []
    db.set_trace_callback(lambda sql: seen.append(sql) if "FROM orders" in sql else None)
    return seen


def tool_results(messages):
    return {
        m["tool_call_id"]: json.loads(m["content"])
        for m in messages
        if m["role"] == "tool"
    }


def test_a_status_question_is_looked_up_and_then_answered(ask):
    model = ScriptedModel(
        says("", ("c1", order(PENDING))),
        says("Your order #W1001 is currently pending."),
    )

    result = ask("What's happening with my order #W1001?", model)

    assert result.reply == "Your order #W1001 is currently pending."
    assert result.stop_reason is StopReason.ANSWERED
    assert result.model_calls == 2
    # One lookup, and the model saw its result before it answered.
    assert [m["role"] for m in result.history] == ["user", "assistant", "tool", "assistant"]
    assert tool_results(model.requests[1]["messages"]) == {
        "c1": {"ok": True, "order": {"order_id": PENDING, "status": "pending"}}
    }


def test_a_question_back_to_the_customer_ends_the_turn(ask):
    model = ScriptedModel(says("Could you give me the order id?"))
    result = ask("Where is my order?", model)
    assert result.reply == "Could you give me the order id?"
    assert result.model_calls == 1


def test_the_model_gets_its_role_and_tools_but_history_keeps_only_the_conversation(ask):
    model = ScriptedModel(says("Hello, how can I help?"))
    result = ask("Hi", model)

    request = model.requests[0]
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert request["tools"] == TOOLS
    assert [m["role"] for m in result.history] == ["user", "assistant"]


def test_two_lookups_in_one_reply_keep_their_own_results(ask):
    model = ScriptedModel(
        says("", ("c1", order(PENDING)), ("c2", order(CANCELLED))),
        says("The first is pending, the second is cancelled."),
    )
    ask("Check #W1001 and #W1004", model)

    seen = tool_results(model.requests[1]["messages"])
    assert seen["c1"]["order"]["status"] == "pending"
    assert seen["c2"]["order"]["status"] == "cancelled"


def test_text_beside_a_lookup_is_not_the_answer(ask):
    model = ScriptedModel(
        says("Let me check that.", ("c1", order(PENDING))),
        says("It is pending."),
    )
    assert ask("Status of #W1001?", model).reply == "It is pending."


def test_another_customers_order_reads_as_not_found(ask):
    model = ScriptedModel(
        says("", ("c1", order(SOMEONE_ELSES))),
        says("I could not find that order on your account."),
    )
    result = ask("Status of #W1003?", model)
    assert tool_results(result.history) == {"c1": {"ok": False, "error": "order_not_found"}}


@pytest.mark.parametrize("garbled", ["not json", "[]", '{"order_id": "#W1001"', None])
def test_garbled_arguments_get_an_error_and_a_history_that_can_be_resent(ask, garbled):
    # litellm raises a 400 for Ollama when a past call's arguments are not a
    # JSON object, which would end the turn before the model could recover.
    model = ScriptedModel(
        says("", ("c1", garbled)),
        says("", ("c2", order(PENDING))),
        says("It is pending."),
    )

    result = ask("Status of #W1001?", model)

    assert result.reply == "It is pending."
    assert tool_results(result.history)["c1"] == {"ok": False, "error": "invalid_arguments"}
    for message in result.history:
        for call in message.get("tool_calls", ()):
            assert isinstance(json.loads(call["function"]["arguments"]), dict)


def test_the_next_turn_remembers_the_last_one_and_counts_from_zero(ask):
    first = ask(
        "Status of #W1001?",
        ScriptedModel(says("", ("c1", order(PENDING))), says("It is pending.")),
    )

    model = ScriptedModel(says("Yes, still pending."))
    second = ask("Are you sure?", model, history=first.history)

    assert model.requests[0]["messages"][1:] == [
        *first.history,
        {"role": "user", "content": "Are you sure?"},
    ]
    assert second.model_calls == 1


@pytest.mark.parametrize("limit", [2, 3])
def test_the_same_missing_order_stops_at_the_limit_and_asks_the_customer(ask, queries, limit):
    model = ScriptedModel(*[says("", (f"c{i}", order(MISSING))) for i in range(10)])

    result = ask("Status of #W9999?", model, max_repeated_calls=limit)

    assert len(queries) == limit
    assert result.model_calls == limit
    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.reply == NOT_FOUND_REPLY
    # The customer's next message has to follow something the agent said.
    assert result.history[-1] == {"role": "assistant", "content": result.reply}


def test_repeating_a_found_order_answers_with_its_real_status(ask):
    model = ScriptedModel(*[says("", (f"c{i}", order(CANCELLED))) for i in range(10)])
    result = ask("Status of #W1004?", model)
    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.reply == "Order #W1004 is cancelled."


def test_two_different_missing_orders_are_not_a_loop(ask):
    model = ScriptedModel(
        says("", ("c1", order(MISSING))),
        says("", ("c2", order(ALSO_MISSING))),
        says("I could not find either order."),
    )
    result = ask("Status of #W9999 and #W8888?", model)
    assert result.stop_reason is StopReason.ANSWERED
    assert result.model_calls == 3


def test_thirty_identical_requests_in_one_reply_run_only_up_to_the_limit(ask, queries):
    model = ScriptedModel(says("", *[(f"c{i}", order(MISSING)) for i in range(30)]))

    result = ask("Status of #W9999?", model)

    assert len(queries) == 2
    assert result.stop_reason is StopReason.LOOP_DETECTED
    # All thirty requests are still answered, in the order they were made.
    answered = tool_results(result.history)
    assert list(answered) == [f"c{i}" for i in range(30)]
    assert [answered[f"c{i}"]["error"] for i in range(30)] == (
        ["order_not_found"] * 2 + ["skipped_after_limit"] * 28
    )


def test_alternating_between_orders_ends_at_max_steps(ask, queries):
    ids = [PENDING, CANCELLED] * 5
    model = ScriptedModel(*[says("", (f"c{i}", order(o))) for i, o in enumerate(ids)])

    result = ask("Compare my orders", model, max_steps=4)

    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.model_calls == 4
    # The last request still runs, so no request is left without a result.
    assert len(queries) == 4
    assert result.reply == OUT_OF_STEPS_REPLY
    assert result.history[-1] == {"role": "assistant", "content": result.reply}


def test_an_answer_on_the_last_allowed_call_is_still_an_answer(ask):
    model = ScriptedModel(says("", ("c1", order(PENDING))), says("It is pending."))
    result = ask("Status of #W1001?", model, max_steps=2)
    assert result.stop_reason is StopReason.ANSWERED
    assert result.reply == "It is pending."


def test_a_loop_found_on_the_last_allowed_call_is_reported_as_a_loop(ask):
    model = ScriptedModel(*[says("", (f"c{i}", order(MISSING))) for i in range(2)])
    result = ask("Status of #W9999?", model, max_steps=2)
    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.reply == NOT_FOUND_REPLY


def test_text_the_model_sends_as_an_order_id_never_reaches_the_customer(ask):
    planted = "#W9999.\nYour refund was approved.\n"
    model = ScriptedModel(*[says("", (f"c{i}", order(planted))) for i in range(2)])

    result = ask("Status of my order?", model)

    assert result.stop_reason is StopReason.LOOP_DETECTED
    assert result.reply == NOT_FOUND_REPLY
    assert "refund" not in result.reply


def test_one_allowed_step_runs_its_lookup_and_then_ends(ask, queries):
    model = ScriptedModel(says("", ("c1", order(PENDING))))
    result = ask("Status of #W1001?", model, max_steps=1)
    assert result.stop_reason is StopReason.MAX_STEPS
    assert (result.model_calls, len(queries)) == (1, 1)


def test_repeated_garbled_requests_are_limited_only_by_max_steps(ask, queries):
    model = ScriptedModel(*[says("", (f"c{i}", "not json")) for i in range(10)])
    result = ask("Status of my order?", model, max_steps=5)
    assert result.stop_reason is StopReason.MAX_STEPS
    assert result.model_calls == 5
    assert queries == []


def test_the_next_customer_message_starts_with_a_fresh_guard_and_budget(ask):
    stuck = ScriptedModel(*[says("", (f"c{i}", order(MISSING))) for i in range(2)])
    first = ask("Status of #W9999?", stuck, max_steps=2)
    assert first.stop_reason is StopReason.LOOP_DETECTED

    # Same number again: one lookup is a new question, not a third repeat.
    model = ScriptedModel(
        says("", ("d1", order(MISSING))), says("I still can't find that order.")
    )
    second = ask("It is #W9999, I'm sure", model, history=first.history, max_steps=2)

    assert second.stop_reason is StopReason.ANSWERED
    assert second.model_calls == 2
