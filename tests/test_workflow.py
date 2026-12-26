import pytest

from eligibility import Decision, RefundTiming
from store import get_order_for_customer, import_orders, init_db, open_db
from test_store import FIXTURE, OWNER, STRANGER  # noqa: F401  (shared fixture data)
from workflow import (
    StaleProposal,
    UnknownOrder,
    UnknownProposal,
    confirm_cancellation,
    propose_cancellation,
)

CARD_ORDER = "#W1001"        # pending, credit_card
GIFT_ORDER = "#W1002"        # pending, gift_card
CANCELLED_ORDER = "#W1004"   # already cancelled
AT = "2026-12-23T10:00:00+00:00"


@pytest.fixture
def source_file(tmp_path):
    import json

    path = tmp_path / "db.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return path


@pytest.fixture
def db_path(tmp_path, source_file):
    path = tmp_path / "sandbox.db"
    db = open_db(path)
    init_db(db)
    import_orders(db, source_file)
    db.close()
    return path


@pytest.fixture
def db(db_path):
    connection = open_db(db_path)
    yield connection
    connection.close()


def status_of(db, order_id, customer_id=OWNER):
    order = get_order_for_customer(db, order_id=order_id, customer_id=customer_id)
    return None if order is None else order.status


def committed_count(db):
    return db.execute(
        "SELECT COUNT(*) FROM cancellation_proposals WHERE committed_at IS NOT NULL"
    ).fetchone()[0]


def test_a_proposal_survives_reopening_and_confirms_exactly_once(db_path):
    first = open_db(db_path)
    proposal = propose_cancellation(
        first,
        customer_id=OWNER,
        order_id=CARD_ORDER,
        reason="no longer needed",
        proposal_id="p1",
    )
    assert proposal.decision is Decision.CANCEL_OK
    assert proposal.refund is RefundTiming.FIVE_TO_SEVEN_BUSINESS_DAYS
    assert proposal.proposal_id == "p1"
    # Proposing changes nothing.
    assert status_of(first, CARD_ORDER) == "pending"
    first.close()

    second = open_db(db_path)
    try:
        committed = confirm_cancellation(
            second, customer_id=OWNER, proposal_id="p1", now=AT
        )
        assert committed.order_id == CARD_ORDER
        assert committed.refund is RefundTiming.FIVE_TO_SEVEN_BUSINESS_DAYS
        assert committed.committed_at == AT
        assert status_of(second, CARD_ORDER) == "cancelled"

        # The customer taps confirm again.
        replay = confirm_cancellation(
            second, customer_id=OWNER, proposal_id="p1", now="2027-01-01T00:00:00+00:00"
        )
        assert replay == committed
        assert committed_count(second) == 1
    finally:
        second.close()


def test_proposing_does_not_cancel(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=GIFT_ORDER, reason="ordered by mistake",
        proposal_id="p2",
    )
    assert status_of(db, GIFT_ORDER) == "pending"
    assert committed_count(db) == 0


def test_an_ineligible_order_saves_no_proposal(db):
    proposal = propose_cancellation(
        db, customer_id=OWNER, order_id=CANCELLED_ORDER, reason="no longer needed"
    )
    assert proposal.decision is Decision.NOT_PENDING
    assert proposal.proposal_id is None
    assert db.execute("SELECT COUNT(*) FROM cancellation_proposals").fetchone()[0] == 0


def test_a_reason_outside_the_policy_saves_no_proposal(db):
    proposal = propose_cancellation(
        db, customer_id=OWNER, order_id=CARD_ORDER, reason="changed my mind"
    )
    assert proposal.decision is Decision.BAD_REASON
    assert proposal.proposal_id is None


def test_another_customers_order_cannot_be_proposed(db):
    with pytest.raises(UnknownOrder):
        propose_cancellation(
            db, customer_id=OWNER, order_id="#W1003", reason="no longer needed"
        )


def test_a_missing_order_cannot_be_proposed(db):
    with pytest.raises(UnknownOrder):
        propose_cancellation(
            db, customer_id=OWNER, order_id="#W9999", reason="no longer needed"
        )


def test_another_customer_cannot_confirm_a_proposal(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=CARD_ORDER, reason="no longer needed",
        proposal_id="p3",
    )
    with pytest.raises(UnknownProposal):
        confirm_cancellation(db, customer_id=STRANGER, proposal_id="p3", now=AT)
    assert status_of(db, CARD_ORDER) == "pending"
    assert committed_count(db) == 0


def test_an_unknown_proposal_is_refused(db):
    with pytest.raises(UnknownProposal):
        confirm_cancellation(db, customer_id=OWNER, proposal_id="never", now=AT)


def test_an_order_that_shipped_since_the_proposal_blocks_confirmation(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=CARD_ORDER, reason="no longer needed",
        proposal_id="p4",
    )
    db.execute("UPDATE orders SET status = 'delivered' WHERE order_id = ?", (CARD_ORDER,))

    with pytest.raises(StaleProposal, match="not_pending"):
        confirm_cancellation(db, customer_id=OWNER, proposal_id="p4", now=AT)
    assert committed_count(db) == 0


def test_a_changed_refund_timing_blocks_confirmation(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=CARD_ORDER, reason="no longer needed",
        proposal_id="p5",
    )
    # The customer agreed to 5 to 7 business days; the source is now a gift
    # card, so we would quote an immediate refund instead.
    db.execute(
        "UPDATE orders SET original_payment_source = 'gift_card' WHERE order_id = ?",
        (CARD_ORDER,),
    )

    with pytest.raises(StaleProposal, match="immediate"):
        confirm_cancellation(db, customer_id=OWNER, proposal_id="p5", now=AT)
    assert status_of(db, CARD_ORDER) == "pending"
    assert committed_count(db) == 0


def test_a_blocked_confirmation_leaves_no_open_transaction(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=CARD_ORDER, reason="no longer needed",
        proposal_id="p6",
    )
    db.execute("UPDATE orders SET status = 'delivered' WHERE order_id = ?", (CARD_ORDER,))
    with pytest.raises(StaleProposal):
        confirm_cancellation(db, customer_id=OWNER, proposal_id="p6", now=AT)

    # A rollback that never ran would make this fail with "cannot start a
    # transaction within a transaction".
    db.execute("BEGIN IMMEDIATE")
    db.execute("COMMIT")


def test_two_proposals_on_one_order_cannot_both_commit(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=GIFT_ORDER, reason="no longer needed",
        proposal_id="first",
    )
    propose_cancellation(
        db, customer_id=OWNER, order_id=GIFT_ORDER, reason="ordered by mistake",
        proposal_id="second",
    )

    confirm_cancellation(db, customer_id=OWNER, proposal_id="first", now=AT)

    # The order is cancelled now, so the second proposal is stale.
    with pytest.raises(StaleProposal):
        confirm_cancellation(db, customer_id=OWNER, proposal_id="second", now=AT)
    assert committed_count(db) == 1


def test_the_committed_timestamp_is_recorded_on_the_proposal(db):
    propose_cancellation(
        db, customer_id=OWNER, order_id=GIFT_ORDER, reason="no longer needed",
        proposal_id="p7",
    )
    confirm_cancellation(db, customer_id=OWNER, proposal_id="p7", now=AT)

    stored = db.execute(
        "SELECT committed_at FROM cancellation_proposals WHERE proposal_id = 'p7'"
    ).fetchone()[0]
    assert stored == AT


def test_a_second_connection_replays_instead_of_cancelling_again(db_path):
    proposer = open_db(db_path)
    propose_cancellation(
        proposer, customer_id=OWNER, order_id=GIFT_ORDER,
        reason="no longer needed", proposal_id="shared",
    )
    proposer.close()

    # Two connections to the same file, each confirming the same proposal.
    # Sequential rather than threaded, so this proves the replay path across
    # connections, not that BEGIN IMMEDIATE serialises concurrent writers.
    one, two = open_db(db_path), open_db(db_path)
    try:
        first = confirm_cancellation(one, customer_id=OWNER, proposal_id="shared", now=AT)
        second = confirm_cancellation(
            two, customer_id=OWNER, proposal_id="shared", now="2027-06-01T00:00:00+00:00"
        )
        assert first == second
        assert committed_count(two) == 1
        assert status_of(two, GIFT_ORDER) == "cancelled"
    finally:
        one.close()
        two.close()
