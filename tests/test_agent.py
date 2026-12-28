import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import StopReason, run_turn
from config import load_config
from conftest import OWNER
from tools import TOOLS

PENDING = "#W1001"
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
    settings = load_config(Path(__file__).resolve().parent.parent / "config.yaml")

    def ask(text, model, history=()):
        return run_turn(
            db,
            customer_id=OWNER,
            messages=[*history, {"role": "user", "content": text}],
            settings=settings,
            transport=model,
        )

    return ask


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
