"""The two service operations behind a cancellation.

Deterministic: no model, and the only clock is injectable. Given the same
arguments and the same database state, these decide the same way every time.
"""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from eligibility import Decision, RefundTiming, assess_cancellation
from store import (
    commit_cancellation,
    get_order_for_customer,
    load_proposal_for_customer,
    save_proposal,
)


class WorkflowError(Exception):
    """Base for every refusal this module raises."""


class UnknownOrder(WorkflowError):
    """No such order on that customer's account."""


class UnknownProposal(WorkflowError):
    """No such proposal raised by that customer."""


class StaleProposal(WorkflowError):
    """The order changed since the proposal, so the quote no longer holds."""


@dataclass(frozen=True)
class Proposal:
    decision: Decision
    refund: RefundTiming
    # Set only when the decision is CANCEL_OK. A refusal saves nothing.
    proposal_id: str | None = None


@dataclass(frozen=True)
class Cancellation:
    proposal_id: str
    order_id: str
    refund: RefundTiming
    committed_at: str


def propose_cancellation(
    db: sqlite3.Connection,
    *,
    customer_id: str,
    order_id: str,
    reason: str,
    proposal_id: str | None = None,
) -> Proposal:
    """Assess one order and save a proposal when it may be cancelled.

    The order stays pending. Nothing is cancelled until confirmation.
    """
    order = get_order_for_customer(db, order_id=order_id, customer_id=customer_id)
    if order is None:
        # The agent reads the customer's orders before proposing, so an id it
        # cannot find afterwards is a bug or a race, not a customer mistake.
        raise UnknownOrder(f"no order {order_id!r} on account {customer_id!r}")

    assessment = assess_cancellation(
        order_user_id=order.customer_id,
        requesting_user_id=customer_id,
        status=order.status,
        reason=reason,
        original_payment_source=order.original_payment_source,
    )
    if assessment.decision is not Decision.CANCEL_OK:
        return Proposal(assessment.decision, assessment.refund)

    saved_id = proposal_id or uuid4().hex
    save_proposal(
        db,
        proposal_id=saved_id,
        customer_id=customer_id,
        order_id=order_id,
        reason=reason,
        refund=assessment.refund.value,
    )
    return Proposal(assessment.decision, assessment.refund, saved_id)


def confirm_cancellation(
    db: sqlite3.Connection,
    *,
    customer_id: str,
    proposal_id: str,
    now: str | None = None,
) -> Cancellation:
    """Cancel the order a confirmed proposal names, exactly once."""
    db.execute("BEGIN IMMEDIATE")
    try:
        proposal = load_proposal_for_customer(
            db, proposal_id=proposal_id, customer_id=customer_id
        )
        if proposal is None:
            raise UnknownProposal(
                f"no proposal {proposal_id!r} raised by {customer_id!r}"
            )

        if proposal.committed_at is not None:
            # A retry replays the saved result rather than cancelling again.
            result = _result(proposal, proposal.committed_at)
            db.execute("COMMIT")
            return result

        order = get_order_for_customer(
            db, order_id=proposal.order_id, customer_id=customer_id
        )
        if order is None:
            raise StaleProposal(f"order {proposal.order_id!r} is gone")

        current = assess_cancellation(
            order_user_id=order.customer_id,
            requesting_user_id=customer_id,
            status=order.status,
            reason=proposal.reason,
            original_payment_source=order.original_payment_source,
        )
        # Both halves matter: the order must still be cancellable, and the
        # refund the customer agreed to must still be the one we would quote.
        if (
            current.decision is not Decision.CANCEL_OK
            or current.refund.value != proposal.refund
        ):
            raise StaleProposal(
                f"order {proposal.order_id!r} changed since the proposal: "
                f"now {current.decision.value}/{current.refund.value}, "
                f"agreed cancel_ok/{proposal.refund}"
            )

        committed_at = now or datetime.now(timezone.utc).isoformat()
        commit_cancellation(
            db,
            proposal_id=proposal.proposal_id,
            order_id=proposal.order_id,
            committed_at=committed_at,
        )
        db.execute("COMMIT")
        return _result(proposal, committed_at)
    except Exception:
        db.execute("ROLLBACK")
        raise


def _result(proposal, committed_at: str) -> Cancellation:
    return Cancellation(
        proposal_id=proposal.proposal_id,
        order_id=proposal.order_id,
        refund=RefundTiming(proposal.refund),
        committed_at=committed_at,
    )
