"""The only place this project calls a model.

Everything else takes the reply as data. That keeps the tests offline, and it
means switching from a local model to a hosted one is a model string in
config.yaml rather than an edit spread across the codebase.

This module knows nothing about orders. The caller supplies the tool
definitions, so the retail surface stays in tools.py.

The errors raised here are safe to log. Their text names the model, the kind
of failure and its status, and never repeats what the provider or the model
wrote, because a provider can echo an API key back in its error. Log the text
only: a full traceback includes the original provider error, key and all.
"""

from dataclasses import dataclass
from typing import Protocol

from config import LlmSettings


class ModelUnavailable(Exception):
    """A failure that retrying might survive: a timeout, a refused
    connection, a rate limit, a provider outage, or a reply we cannot use.

    Distinct from a tool error on purpose. A tool error goes back to the model
    to read and recover from; a model we cannot reach is not something the
    model can fix, so the application handles it.
    """


class ModelMisconfigured(Exception):
    """A failure no retry will fix: a rejected key, an unknown model, a
    malformed request. Somebody has to change config.yaml or the environment.
    """


class ConversationRejected(Exception):
    """The provider refused this conversation: it is too long for the model, or
    a content filter blocked it. The configuration is fine, and sending the
    same conversation again would most likely fail again.
    """


class ReplyTruncated(Exception):
    """The model reached max_tokens partway through, so the reply stops in the
    middle of a sentence or a tool call. Half an answer can read as a whole
    one, so none of it is used.
    """


# A timeout and a rate limit are worth retrying. Every other 4xx means the
# request itself was wrong.
RETRYABLE_STATUSES = frozenset({408, 429})

# Both arrive as a plain 400, like a malformed request, so only the name tells
# them apart. These are litellm's class names, matched as text because this
# module does not import litellm until it sends something.
CONVERSATION_ERRORS = frozenset(
    {"ContextWindowExceededError", "ContentPolicyViolationError"}
)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    # JSON text, exactly as the provider sent it. tools.run_tool decodes it,
    # because malformed arguments are an answer the model has to read.
    arguments: str


@dataclass(frozen=True)
class ModelReply:
    text: str | None
    tool_calls: tuple[ToolCall, ...] = ()


class Transport(Protocol):
    """Anything shaped like litellm.completion. Tests pass a stub."""

    def __call__(self, **kwargs: object) -> object: ...


def complete(
    messages: list[dict],
    *,
    settings: LlmSettings,
    tools: list[dict] | None = None,
    transport: Transport | None = None,
) -> ModelReply:
    """Send one request and return the reply as plain data."""
    _check_prefix(settings.model)

    request: dict[str, object] = {
        "model": settings.model,
        "messages": messages,
        "temperature": settings.temperature,
        "max_tokens": settings.max_tokens,
        "timeout": settings.timeout_seconds,
        # Left out, the OpenAI client retries twice by itself. The customer
        # would wait up to three timeouts for what we count as one call.
        "max_retries": 0,
    }
    if tools:
        request["tools"] = tools
    # None means the provider's own endpoint, so the key is left out entirely
    # rather than sent as null.
    api_base = settings.effective_api_base
    if api_base is not None:
        request["api_base"] = api_base

    send = transport or _litellm
    try:
        response = send(**request)
    except Exception as error:  # noqa: BLE001 - every provider raises its own
        failure = _classify(error, settings.model)
        if failure is None:
            raise
        raise failure from error

    return _reply(response, settings.model)


def _check_prefix(model: str) -> None:
    # Measured, not guessed: ollama/ routes to Ollama's completion endpoint,
    # which carries no tool definitions, so the model silently stops making
    # tool calls. ollama_chat/ reaches the chat endpoint, which does.
    if model.startswith("ollama/"):
        raise ModelMisconfigured(
            f"{model!r} drops tool definitions. Use "
            f"'ollama_chat/{model.removeprefix('ollama/')}' instead."
        )


def _classify(error: Exception, model: str) -> Exception | None:
    """Decide whether to retry, fix the configuration, or start over. None
    means the provider did not fail: the error is a bug in our own code.

    Read off the class name and status code rather than the class itself, so
    the tests never load litellm.
    """
    name = type(error).__name__
    status = getattr(error, "status_code", None)
    detail = f"{model}: {name} status={status}"
    if name in CONVERSATION_ERRORS:
        return ConversationRejected(detail)
    # litellm puts a status on provider failures, a refused connection included.
    # The two types here cover a transport that raises the socket error itself.
    # Not OSError, which would also take in a missing or unreadable file.
    if not isinstance(status, int):
        socket_failed = isinstance(error, (ConnectionError, TimeoutError))
        return ModelUnavailable(detail) if socket_failed else None
    if 400 <= status < 500 and status not in RETRYABLE_STATUSES:
        return ModelMisconfigured(detail)
    return ModelUnavailable(detail)


def _litellm(**request: object) -> object:
    # Imported here so the test suite never loads it.
    import litellm

    return litellm.completion(**request)


def _reply(response: object, model: str) -> ModelReply:
    try:
        # Why the model stopped. A request can succeed and still say the reply
        # was blocked or cut short, whatever text came with it.
        finish_reason = response.choices[0].finish_reason
        message = response.choices[0].message
        calls = tuple(
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            )
            for call in (message.tool_calls or ())
        )
        # Providers send "" for a reply that is only tool calls, and a small
        # model sometimes sends whitespace. Neither is something to say.
        text = (message.content or "").strip() or None
    except (AttributeError, IndexError, TypeError) as error:
        raise ModelUnavailable(
            f"{model} sent an unreadable reply: {type(error).__name__}"
        ) from error

    if finish_reason == "content_filter":
        raise ConversationRejected(f"{model}: reply blocked by a content filter")
    # shortcut: litellm reports "tool_calls" when Ollama cuts off a reply that
    # holds a tool call, so that case gets through. Harmless while tools only
    # read; recheck in the live evaluation.
    if finish_reason == "length":
        raise ReplyTruncated(f"{model}: reply cut off at max_tokens")

    # Nothing to say and nothing to do. The agent cannot act on this.
    if text is None and not calls:
        raise ModelUnavailable(f"{model} returned neither text nor a tool call")

    seen_ids: set[str] = set()
    for call in calls:
        # The id pairs the tool result back to this request. Without it the
        # conversation cannot continue, whatever the arguments look like.
        if not isinstance(call.id, str) or not call.id.strip():
            raise ModelUnavailable(f"{model} returned a tool call with no id")
        # Two calls sharing an id make their results indistinguishable.
        if call.id in seen_ids:
            raise ModelUnavailable(f"{model} returned two tool calls with one id")
        seen_ids.add(call.id)

    return ModelReply(text=text, tool_calls=calls)
