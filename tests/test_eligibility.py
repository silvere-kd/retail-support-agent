import pytest

from eligibility import (
    CancellationAssessment,
    Decision,
    PaymentMethod,
    RefundTiming,
    assess_cancellation,
)

OWNER = "mia_garcia_4516"


def assess(**overrides):
    """An owner cancelling a pending order for an allowed reason."""
    return assess_cancellation(
        **{
            "order_user_id": OWNER,
            "requesting_user_id": OWNER,
            "status": "pending",
            "reason": "no longer needed",
            "original_payment_source": "gift_card",
            **overrides,
        }
    )


def test_gift_card_refunds_immediately():
    assert assess() == (Decision.CANCEL_OK, RefundTiming.IMMEDIATE)


@pytest.mark.parametrize("source", ["credit_card", "paypal"])
def test_other_sources_refund_in_five_to_seven_business_days(source):
    assert assess(original_payment_source=source) == (
        Decision.CANCEL_OK,
        RefundTiming.FIVE_TO_SEVEN_BUSINESS_DAYS,
    )


@pytest.mark.parametrize("reason", sorted({"no longer needed", "ordered by mistake"}))
def test_both_policy_reasons_are_accepted(reason):
    assert assess(reason=reason).decision is Decision.CANCEL_OK


def test_a_stranger_cannot_cancel():
    assert assess(requesting_user_id="yusuf_rossi_9620") == (
        Decision.NOT_OWNER,
        RefundTiming.NONE,
    )


def test_ownership_is_compared_exactly():
    # The requester id is authenticated, so case must not grant access.
    assert assess(requesting_user_id=OWNER.upper()).decision is Decision.NOT_OWNER


@pytest.mark.parametrize("status", ["processed", "delivered", "cancelled"])
def test_only_pending_orders_cancel(status):
    assert assess(status=status) == (Decision.NOT_PENDING, RefundTiming.NONE)


@pytest.mark.parametrize(
    "reason",
    [
        "changed my mind",
        "",
        # Near-miss on an allowed reason: mapping the customer's words is the
        # agent's job, so this must not slip through.
        "No Longer Needed",
    ],
)
def test_reasons_outside_the_policy_are_refused(reason):
    assert assess(reason=reason) == (Decision.BAD_REASON, RefundTiming.NONE)


def test_a_stranger_on_a_delivered_order_is_told_only_that_they_are_not_the_owner():
    # Ownership outranks status, so a probe learns nothing about the order.
    assert assess(
        requesting_user_id="yusuf_rossi_9620", status="delivered", reason="whatever"
    ) == (Decision.NOT_OWNER, RefundTiming.NONE)


def test_status_outranks_a_bad_reason_once_ownership_passes():
    assert assess(status="delivered", reason="changed my mind") == (
        Decision.NOT_PENDING,
        RefundTiming.NONE,
    )


@pytest.mark.parametrize(
    ("order_user_id", "requesting_user_id"),
    [(OWNER, "  "), ("", OWNER), ("   ", "")],
)
def test_blank_user_ids_are_rejected(order_user_id, requesting_user_id):
    with pytest.raises(ValueError, match="blank user id"):
        assess(
            order_user_id=order_user_id, requesting_user_id=requesting_user_id
        )


@pytest.mark.parametrize("source", ["", "   ", "bitcoin", "GIFT_CARD"])
def test_an_unusable_payment_source_is_an_error_not_a_decision(source):
    with pytest.raises(ValueError, match="payment source"):
        assess(original_payment_source=source)


def test_a_refused_request_never_reaches_the_payment_source():
    # A stranger's garbage payment data must not raise; they are refused first.
    assert assess(
        requesting_user_id="yusuf_rossi_9620", original_payment_source="bitcoin"
    ).decision is Decision.NOT_OWNER


def test_every_refusal_quotes_no_refund():
    refusals = [
        assess(requesting_user_id="yusuf_rossi_9620"),
        assess(status="delivered"),
        assess(reason="changed my mind"),
    ]
    assert all(r.refund is RefundTiming.NONE for r in refusals)


def test_payment_methods_match_the_dataset():
    # The retail data carries exactly these three sources across 500 users.
    assert {m.value for m in PaymentMethod} == {"gift_card", "credit_card", "paypal"}


def test_the_assessment_is_a_plain_pair():
    assert CancellationAssessment(Decision.CANCEL_OK, RefundTiming.IMMEDIATE) == (
        "cancel_ok",
        "immediate",
    )
