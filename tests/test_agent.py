import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent
from agent import NOT_FOUND_REPLY, OUT_OF_STEPS_REPLY, StopReason, run_turn
from config import AgentSettings, load_config
from conftest import OWNER
from tools import TOOLS

PENDING = "#W1001"
MISSING = "#W9999"
ALSO_MISSING = "#W8888"
CANCELLED = "#W1004"
SOMEONE_ELSES = "#W1003"


def says(text, *lookups, finish_reason="stop"):
    """A model reply: some text, and any (id, arguments) lookups it asks for."""
    calls = [
        SimpleNamespace(
            id=call_id,
            function=SimpleNamespace(name="get_order_details", arguments=arguments),
        )
        for call_id, arguments in lookups
    ]
    message = SimpleNamespace(content=text, tool_calls=calls or None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
    )


def order(order_id):
    return json.dumps({"order_id": order_id})


class ScriptedModel:
    """Gives fixed replies in order and keeps every request it was sent. An
    exception in the script is raised, as a failing provider would."""

    def __init__(self, *replies):
        self._replies = list(replies)
        self.requests = []

    def __call__(self, **request):
        self.requests.append(request)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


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


def provider_error(status, text="provider failed", name="ProviderError"):
    return type(name, (Exception,), {"status_code": status})(text)


FAILURES = [
    (provider_error(503), StopReason.MODEL_UNAVAILABLE, logging.WARNING, "try again"),
    (provider_error(401), StopReason.MODEL_MISCONFIGURED, logging.ERROR, "support team"),
    (
        provider_error(400, name="ContextWindowExceededError"),
        StopReason.CONVERSATION_REJECTED,
        logging.WARNING,
        "start a new one",
    ),
    (
        says("Your order has been cancelled and", finish_reason="length"),
        StopReason.REPLY_TRUNCATED,
        logging.WARNING,
        "cut off",
    ),
    (
        says("Your order has been", finish_reason="content_filter"),
        StopReason.CONVERSATION_REJECTED,
        logging.WARNING,
        "start a new one",
    ),
]


@pytest.mark.parametrize("failure, reason, level, advice", FAILURES)
def test_a_model_failure_ends_the_turn_with_a_reply(ask, caplog, failure, reason, level, advice):
    result = ask("Status of #W1001?", ScriptedModel(failure))

    assert result.stop_reason is reason
    assert advice in result.reply
    assert result.model_calls == 1
    assert result.history == [
        {"role": "user", "content": "Status of #W1001?"},
        {"role": "assistant", "content": result.reply},
    ]
    # The operator learns what failed and on which model.
    [record] = [r for r in caplog.records if r.name == "agent"]
    assert record.levelno == level
    assert f"reason={reason.value}" in record.getMessage()
    assert "ollama_chat/" in record.getMessage()


def test_the_log_tells_a_rejected_key_from_an_unknown_model(ask, caplog):
    # Both are misconfigured, and the operator fixes them differently.
    for status in (401, 404):
        ask("Status of #W1001?", ScriptedModel(provider_error(status)))
    assert "status=401" in caplog.messages[0]
    assert "status=404" in caplog.messages[1]


def test_a_failure_after_a_lookup_keeps_the_lookup(ask):
    model = ScriptedModel(says("", ("c1", order(PENDING))), provider_error(500))

    result = ask("Status of #W1001?", model)

    assert result.stop_reason is StopReason.MODEL_UNAVAILABLE
    assert result.model_calls == 2
    assert [m["role"] for m in result.history] == ["user", "assistant", "tool", "assistant"]
    assert tool_results(result.history)["c1"]["order"]["status"] == "pending"


def test_after_an_outage_the_customer_can_carry_on(ask, queries):
    first = ask(
        "Status of #W1001?",
        ScriptedModel(says("", ("c1", order(PENDING))), provider_error(500)),
    )

    model = ScriptedModel(says("It is pending."))
    second = ask("Try again please", model, history=first.history)

    # The model is shown the question and the lookup from before the outage.
    seen = model.requests[0]["messages"]
    assert {"role": "user", "content": "Status of #W1001?"} in seen
    assert tool_results(seen)["c1"]["order"]["status"] == "pending"
    assert second.stop_reason is StopReason.ANSWERED
    assert len(queries) == 1


@pytest.mark.parametrize(
    "status, name",
    [(401, "ProviderError"), (500, "ProviderError"), (400, "ContextWindowExceededError")],
)
def test_a_key_in_a_provider_error_reaches_nobody(ask, caplog, status, name):
    caplog.set_level(logging.DEBUG)
    leaky = provider_error(status, "bad key sk-secret-123", name)

    result = ask("Status of #W1001?", ScriptedModel(leaky))

    assert "sk-secret-123" not in json.dumps([result.reply, result.history])
    # caplog.text includes tracebacks, so logging the exception would fail too.
    assert caplog.records
    assert "sk-secret-123" not in caplog.text


@pytest.mark.parametrize("bug", [TypeError("a bug"), AssertionError("a bug")])
def test_a_bug_inside_the_transport_still_raises(ask, bug):
    with pytest.raises(type(bug), match="a bug"):
        ask("Status of #W1001?", ScriptedModel(bug))


def test_a_bug_in_our_own_code_still_raises(ask, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("a bug, not an outage")

    monkeypatch.setattr(agent, "complete", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        ask("Status of #W1001?", ScriptedModel())
