"""Cancellation eligibility, taken from the written retail policy.

Pure functions: no database, no model, no I/O. The caller supplies the
authenticated requester, the canonical reason and the order's own payment
source.
"""

from enum import StrEnum
from typing import NamedTuple

# The policy names exactly these two. Mapping a customer's own words onto one
# of them belongs to the agent, so matching here stays exact.
ALLOWED_REASONS = frozenset({"no longer needed", "ordered by mistake"})

# The data carries four statuses (pending, processed, delivered, cancelled);
# the policy allows cancellation from this one only.
CANCELLABLE_STATUS = "pending"


class Decision(StrEnum):
    NOT_OWNER = "not_owner"
    NOT_PENDING = "not_pending"
    BAD_REASON = "bad_reason"
    CANCEL_OK = "cancel_ok"


class RefundTiming(StrEnum):
    NONE = "none"
    IMMEDIATE = "immediate"
    # The policy says "5 to 7 business days". Naming the range beats picking a
    # number, which would invent precision the policy does not have.
    FIVE_TO_SEVEN_BUSINESS_DAYS = "five_to_seven_business_days"


class PaymentMethod(StrEnum):
    GIFT_CARD = "gift_card"
    CREDIT_CARD = "credit_card"
    PAYPAL = "paypal"


class CancellationAssessment(NamedTuple):
    decision: Decision
    # NONE on every refusal: a denied request refunds nothing.
    refund: RefundTiming


def assess_cancellation(
    *,
    order_user_id: str,
    requesting_user_id: str,
    status: str,
    reason: str,
    original_payment_source: str,
) -> CancellationAssessment:
    """Decide whether one order may be cancelled, and what refund to quote."""
    # Blank on both sides would otherwise compare equal and pass as owner.
    if not order_user_id.strip() or not requesting_user_id.strip():
        raise ValueError(
            f"blank user id: order={order_user_id!r} "
            f"requester={requesting_user_id!r}"
        )

    # Ownership outranks everything else: telling a stranger the order is not
    # pending would confirm the order exists and leak its status.
    if requesting_user_id != order_user_id:
        return CancellationAssessment(Decision.NOT_OWNER, RefundTiming.NONE)

    if status != CANCELLABLE_STATUS:
        return CancellationAssessment(Decision.NOT_PENDING, RefundTiming.NONE)

    if reason not in ALLOWED_REASONS:
        return CancellationAssessment(Decision.BAD_REASON, RefundTiming.NONE)

    # Validated last, so a refused request never needs usable payment data.
    try:
        source = PaymentMethod(original_payment_source)
    except ValueError:
        raise ValueError(
            f"missing or unknown payment source: {original_payment_source!r}"
        ) from None

    if source is PaymentMethod.GIFT_CARD:
        return CancellationAssessment(Decision.CANCEL_OK, RefundTiming.IMMEDIATE)
    return CancellationAssessment(
        Decision.CANCEL_OK, RefundTiming.FIVE_TO_SEVEN_BUSINESS_DAYS
    )
