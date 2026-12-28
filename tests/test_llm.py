import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import LlmSettings
from llm import (
    ConversationRejected,
    ModelMisconfigured,
    ModelReply,
    ModelUnavailable,
    ReplyTruncated,
    ToolCall,
    complete,
)

TOOLS = [{"type": "function", "function": {"name": "get_order_details"}}]


def settings(**overrides):
    return LlmSettings(
        **{
            "model": "ollama_chat/qwen3:14b",
            "api_base": "http://host.docker.internal:11434",
            "temperature": 0.0,
            "timeout_seconds": 180,
            "max_tokens": 1024,
            **overrides,
        }
    )


def reply(content=None, tool_calls=None, finish_reason="stop"):
    """A response shaped like litellm's."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)]
    )


def tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=arguments)
    )


class Recorder:
    """A transport that records the request and returns a canned reply."""

    def __init__(self, response=None, error=None):
        self.response = response if response is not None else reply("hello")
        self.error = error
        self.request = None

    def __call__(self, **request):
        self.request = request
        if self.error is not None:
            raise self.error
        return self.response


MESSAGES = [{"role": "user", "content": "where is my order?"}]


def test_a_text_reply_comes_back_as_text():
    sent = Recorder(reply("Your order is on its way."))
    assert complete(MESSAGES, settings=settings(), transport=sent) == ModelReply(
        text="Your order is on its way."
    )


def test_a_tool_call_comes_back_as_data():
    sent = Recorder(
        reply("", [tool_call("c1", "get_order_details", '{"order_id": "#W1001"}')])
    )

    result = complete(MESSAGES, settings=settings(), transport=sent)

    assert result == ModelReply(
        text=None,
        tool_calls=(
            ToolCall("c1", "get_order_details", '{"order_id": "#W1001"}'),
        ),
    )


def test_text_and_tool_calls_can_arrive_together():
    sent = Recorder(
        reply("Let me check.", [tool_call("c1", "get_order_details", "{}")])
    )
    result = complete(MESSAGES, settings=settings(), transport=sent)
    assert result.text == "Let me check."
    assert len(result.tool_calls) == 1


def test_arguments_are_left_as_the_provider_sent_them():
    # tools.run_tool decodes them, so malformed JSON stays an answer the
    # model can read rather than an exception here.
    sent = Recorder(reply("", [tool_call("c1", "get_order_details", "not json")]))
    result = complete(MESSAGES, settings=settings(), transport=sent)
    assert result.tool_calls[0].arguments == "not json"


def test_several_tool_calls_keep_their_order():
    sent = Recorder(
        reply(
            "",
            [
                tool_call("c1", "get_order_details", '{"order_id": "#W1"}'),
                tool_call("c2", "get_order_details", '{"order_id": "#W2"}'),
            ],
        )
    )
    result = complete(MESSAGES, settings=settings(), transport=sent)
    assert [c.id for c in result.tool_calls] == ["c1", "c2"]


def test_the_configured_settings_reach_the_provider():
    sent = Recorder()
    complete(MESSAGES, settings=settings(temperature=0.7, max_tokens=256), transport=sent)

    assert sent.request["model"] == "ollama_chat/qwen3:14b"
    assert sent.request["messages"] == MESSAGES
    assert sent.request["temperature"] == 0.7
    assert sent.request["max_tokens"] == 256
    assert sent.request["timeout"] == 180


def test_ollama_is_given_the_configured_endpoint(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_BASE", raising=False)
    sent = Recorder()
    complete(MESSAGES, settings=settings(), transport=sent)
    assert sent.request["api_base"] == "http://host.docker.internal:11434"


def test_a_hosted_model_is_sent_no_endpoint_at_all(monkeypatch):
    # Absent, not None: litellm must fall back to the provider's own.
    monkeypatch.setenv("OLLAMA_API_BASE", "http://localhost:11434")
    sent = Recorder()
    complete(MESSAGES, settings=settings(model="gpt-5.2"), transport=sent)
    assert "api_base" not in sent.request


def test_tools_are_sent_only_when_given():
    with_tools = Recorder()
    complete(MESSAGES, settings=settings(), tools=TOOLS, transport=with_tools)
    assert with_tools.request["tools"] == TOOLS

    without = Recorder()
    complete(MESSAGES, settings=settings(), transport=without)
    assert "tools" not in without.request


def test_the_plain_ollama_prefix_is_refused_with_the_fix():
    with pytest.raises(ModelMisconfigured, match="ollama_chat/qwen3:14b"):
        complete(MESSAGES, settings=settings(model="ollama/qwen3:14b"), transport=Recorder())


def test_the_prefix_is_checked_before_anything_is_sent():
    sent = Recorder()
    with pytest.raises(ModelMisconfigured):
        complete(MESSAGES, settings=settings(model="ollama/qwen3:14b"), transport=sent)
    assert sent.request is None


@pytest.mark.parametrize(
    "error",
    [ConnectionError("refused"), TimeoutError("timed out")],
)
def test_a_socket_failure_becomes_model_unavailable(error):
    sent = Recorder(error=error)
    with pytest.raises(ModelUnavailable, match="ollama_chat/qwen3:14b"):
        complete(MESSAGES, settings=settings(), transport=sent)


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(choices=[]),
        SimpleNamespace(),
        None,
        "a string",
        SimpleNamespace(choices=[SimpleNamespace()]),
    ],
)
def test_an_unreadable_reply_becomes_model_unavailable(response):
    sent = Recorder(response if response is not None else SimpleNamespace(choices=None))
    with pytest.raises(ModelUnavailable, match="unreadable"):
        complete(MESSAGES, settings=settings(), transport=sent)


def test_litellm_is_never_imported_by_the_tests():
    # The default transport imports it lazily, so a green suite proves nothing
    # reached the network path.
    import sys

    assert "litellm" not in sys.modules


class Refused(Exception):
    """A provider error carrying an HTTP status, as litellm's do."""

    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "content", [None, "", "   "]
)
def test_a_reply_with_nothing_to_say_or_do_is_refused(content):
    # A model that returns neither text nor a tool call leaves the agent
    # stuck. Whitespace counts as nothing to say.
    sent = Recorder(reply(content, None))
    with pytest.raises(ModelUnavailable, match="neither text nor a tool call"):
        complete(MESSAGES, settings=settings(), transport=sent)


@pytest.mark.parametrize("call_id", [None, "", "   ", 7])
def test_a_tool_call_without_an_id_is_refused(call_id):
    # The id pairs the tool result back to the request. There is no recovering
    # from its absence, so this is not an error the model gets to read.
    sent = Recorder(
        reply("", [tool_call(call_id, "get_order_details", '{"order_id": "#W1"}')])
    )
    with pytest.raises(ModelUnavailable, match="no id"):
        complete(MESSAGES, settings=settings(), transport=sent)


def test_malformed_arguments_still_survive_the_id_check():
    # Bad arguments stay intact so tools.py can answer invalid_arguments.
    sent = Recorder(reply("", [tool_call("c1", "get_order_details", "not json")]))
    assert complete(
        MESSAGES, settings=settings(), transport=sent
    ).tool_calls[0].arguments == "not json"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_a_rejected_request_is_a_configuration_error(status):
    # A bad key or an unknown model will not fix itself on the next try.
    sent = Recorder(error=Refused(status, "nope"))
    with pytest.raises(ModelMisconfigured, match=str(status)):
        complete(MESSAGES, settings=settings(), transport=sent)


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503])
def test_a_timeout_rate_limit_or_outage_is_worth_retrying(status):
    sent = Recorder(error=Refused(status, "later"))
    with pytest.raises(ModelUnavailable):
        complete(MESSAGES, settings=settings(), transport=sent)


def test_an_error_with_no_status_is_treated_as_temporary():
    # A refused socket carries no HTTP status at all.
    sent = Recorder(error=ConnectionError("connection refused"))
    with pytest.raises(ModelUnavailable):
        complete(MESSAGES, settings=settings(), transport=sent)


def test_the_two_failures_are_not_the_same_exception():
    # agent.py branches on this, so one must not catch the other.
    assert not issubclass(ModelMisconfigured, ModelUnavailable)
    assert not issubclass(ModelUnavailable, ModelMisconfigured)


def test_two_tool_calls_sharing_an_id_are_refused():
    # Different orders, same id: the agent could not say which result is which.
    sent = Recorder(
        reply(
            "",
            [
                tool_call("c1", "get_order_details", '{"order_id": "#W1"}'),
                tool_call("c1", "get_order_details", '{"order_id": "#W2"}'),
            ],
        )
    )
    with pytest.raises(ModelUnavailable, match="two tool calls with one id"):
        complete(MESSAGES, settings=settings(), transport=sent)


# Written out rather than read from CONVERSATION_ERRORS, so dropping a name
# there fails here.
REFUSALS = ["ContextWindowExceededError", "ContentPolicyViolationError"]


@pytest.mark.parametrize("name", REFUSALS)
def test_a_refused_conversation_is_not_blamed_on_the_configuration(name):
    # Both carry a 400, the same status as a malformed request.
    refused = type(name, (Exception,), {"status_code": 400})("too long")
    with pytest.raises(ConversationRejected, match=name):
        complete(MESSAGES, settings=settings(), transport=Recorder(error=refused))


def test_litellm_still_uses_the_names_we_match_on():
    # Read as text: importing litellm is slow and can reach the network.
    package = importlib.util.find_spec("litellm").submodule_search_locations[0]
    source = (Path(package) / "exceptions.py").read_text(encoding="utf-8")
    for name in REFUSALS:
        assert f"class {name}(" in source


@pytest.mark.parametrize(
    "bug",
    [
        TypeError("a bug"),
        AssertionError("a bug"),
        KeyError("a bug"),
        # Both are OSErrors, like a refused connection, but no provider failed.
        FileNotFoundError("a bug"),
        PermissionError("a bug"),
    ],
)
def test_a_bug_in_the_transport_is_not_reported_as_an_outage(bug):
    with pytest.raises(type(bug), match="a bug"):
        complete(MESSAGES, settings=settings(), transport=Recorder(error=bug))


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_errors_never_repeat_what_the_provider_wrote(status):
    leaky = Refused(status, "invalid key sk-secret-123")
    with pytest.raises((ModelMisconfigured, ModelUnavailable)) as raised:
        complete(MESSAGES, settings=settings(), transport=Recorder(error=leaky))
    assert "sk-secret-123" not in str(raised.value)


def test_the_provider_client_is_told_not_to_retry():
    # The OpenAI client otherwise sends one failing request three times.
    sent = Recorder()
    complete(MESSAGES, settings=settings(), transport=sent)
    assert sent.request["max_retries"] == 0


CUT_OFF_CALL = [tool_call("c1", "get_order_details", '{"order_id": "#W1')]


@pytest.mark.parametrize("content", [None, "Your order has been"])
def test_a_filtered_reply_is_refused_even_when_some_text_arrived(content):
    sent = Recorder(reply(content, finish_reason="content_filter"))
    with pytest.raises(ConversationRejected):
        complete(MESSAGES, settings=settings(), transport=sent)


@pytest.mark.parametrize(
    "content, calls",
    [("Your order has been cancelled and", None), ("", None), (None, CUT_OFF_CALL)],
)
def test_a_reply_cut_off_at_the_token_limit_is_refused(content, calls):
    sent = Recorder(reply(content, calls, finish_reason="length"))
    with pytest.raises(ReplyTruncated, match="max_tokens"):
        complete(MESSAGES, settings=settings(), transport=sent)
