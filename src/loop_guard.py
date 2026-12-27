"""Notices when the agent keeps asking the same question.

A customer gives an order number. The agent looks it up, finds nothing, and
looks the same number up again. A local model did this eight times in a row
while the customer waited. This guard tells the agent when a lookup taught it
nothing new, so it can stop and ask the customer instead of retrying.
"""

from tools import ToolResult


class LoopGuard:
    """One guard per customer turn. A new reply builds a new guard."""

    def __init__(self, max_repeated_calls: int = 2) -> None:
        if max_repeated_calls < 1:
            raise ValueError(
                f"max_repeated_calls must be at least 1, got {max_repeated_calls}"
            )
        self._limit = max_repeated_calls
        self._last: tuple[str, str] | None = None
        self._count = 0

    def observe(self, *, order_id: str, result: ToolResult) -> bool:
        """Record one lookup. True means stop calling tools and speak.

        order_id is passed in rather than read off the result because a failed
        lookup does not carry it: run_tool answers order_not_found with no id.
        Without it, two different missing orders would count as one repeat.
        """
        seen = (order_id, _outcome(result))
        if seen == self._last:
            self._count += 1
        else:
            self._last = seen
            self._count = 1
        return self._count >= self._limit


def _outcome(result: ToolResult) -> str:
    """What the agent learned: an order status, or why the lookup failed.

    Prefixed, so a status can never collide with an error code of the same
    spelling.
    """
    if result.ok:
        # A malformed result must not raise inside the agent loop, so a
        # missing status counts as its own outcome rather than an exception.
        return f"status:{(result.order or {}).get('status')}"
    return f"error:{result.error.value if result.error else None}"
