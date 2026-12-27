import json

import pytest

from eligibility import Decision, RefundTiming, assess_cancellation
from store import (
    commit_cancellation,
    get_order_for_customer,
    import_orders,
    init_db,
    load_proposal_for_customer,
    open_db,
    save_proposal,
)

OWNER = "mia_garcia_4516"
STRANGER = "yusuf_rossi_9620"

# Shaped like tau2-bench's db.json, holding only the fields the import reads.
FIXTURE = {
    "users": {
        OWNER: {
            "user_id": OWNER,
            "payment_methods": {
                "credit_card_5051208": {
                    "source": "credit_card",
                    "id": "credit_card_5051208",
                },
                "gift_card_3491931": {"source": "gift_card", "balance": 54.0},
            },
        },
        STRANGER: {
            "user_id": STRANGER,
            "payment_methods": {
                "paypal_3024827": {"source": "paypal", "id": "paypal_3024827"}
            },
        },
    },
    "orders": {
        "#W1001": {
            "order_id": "#W1001",
            "user_id": OWNER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 1463.7,
                    "payment_method_id": "credit_card_5051208",
                }
            ],
        },
        "#W1002": {
            "order_id": "#W1002",
            "user_id": OWNER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 54.0,
                    "payment_method_id": "gift_card_3491931",
                }
            ],
        },
        "#W1003": {
            "order_id": "#W1003",
            "user_id": STRANGER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 20.0,
                    "payment_method_id": "paypal_3024827",
                }
            ],
        },
        # Cancelled orders carry a refund beside the payment. The refund is
        # listed first here so an import that ignores transaction_type picks
        # the wrong entry.
        "#W1004": {
            "order_id": "#W1004",
            "user_id": OWNER,
            "status": "cancelled",
            "payment_history": [
                {
                    "transaction_type": "refund",
                    "amount": 99.0,
                    "payment_method_id": "gift_card_3491931",
                },
                {
                    "transaction_type": "payment",
                    "amount": 99.0,
                    "payment_method_id": "credit_card_5051208",
                },
            ],
        },
        # A payment pointing at a method its owner does not hold.
        "#W1005": {
            "order_id": "#W1005",
            "user_id": OWNER,
            "status": "pending",
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 10.0,
                    "payment_method_id": "paypal_3024827",
                }
            ],
        },
    },
}


@pytest.fixture
def source_file(tmp_path):
    path = tmp_path / "db.json"
    path.write_text(json.dumps(FIXTURE), encoding="utf-8")
    return path


@pytest.fixture
def db(tmp_path, source_file):
    connection = open_db(tmp_path / "sandbox.db")
    init_db(connection)
    import_orders(connection, source_file)
    yield connection
    connection.close()


def test_import_reports_how_many_orders_it_stored(db):
    assert db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 5


def test_importing_twice_leaves_no_duplicates(db, source_file):
    assert import_orders(db, source_file) == 5
    assert db.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 5


def test_a_card_order_reaches_eligibility_and_quotes_the_slow_refund(db):
    order = get_order_for_customer(db, order_id="#W1001", customer_id=OWNER)
    assert order is not None

    assert assess_cancellation(
        order_user_id=order.customer_id,
        requesting_user_id=OWNER,
        status=order.status,
        reason="no longer needed",
        original_payment_source=order.original_payment_source,
    ) == (Decision.CANCEL_OK, RefundTiming.FIVE_TO_SEVEN_BUSINESS_DAYS)


def test_a_gift_card_order_reaches_eligibility_and_quotes_an_immediate_refund(db):
    order = get_order_for_customer(db, order_id="#W1002", customer_id=OWNER)

    assert assess_cancellation(
        order_user_id=order.customer_id,
        requesting_user_id=OWNER,
        status=order.status,
        reason="ordered by mistake",
        original_payment_source=order.original_payment_source,
    ) == (Decision.CANCEL_OK, RefundTiming.IMMEDIATE)


def test_another_customers_order_is_not_returned(db):
    assert get_order_for_customer(db, order_id="#W1003", customer_id=OWNER) is None


def test_a_missing_order_is_not_returned(db):
    assert get_order_for_customer(db, order_id="#W9999", customer_id=OWNER) is None


def test_a_stranger_cannot_tell_a_missing_order_from_one_they_do_not_own(db):
    # Both answers are None, so the lookup leaks no order ids.
    not_theirs = get_order_for_customer(db, order_id="#W1001", customer_id=STRANGER)
    not_real = get_order_for_customer(db, order_id="#W9999", customer_id=STRANGER)
    assert not_theirs == not_real is None


def test_a_refund_entry_does_not_become_the_original_payment(db):
    order = get_order_for_customer(db, order_id="#W1004", customer_id=OWNER)
    # The refund went to the gift card; the original payment was the card.
    assert order.original_payment_source == "credit_card"


def test_a_payment_the_owner_does_not_hold_stores_a_blank_source(db):
    order = get_order_for_customer(db, order_id="#W1005", customer_id=OWNER)
    assert order.original_payment_source == ""


def test_a_blank_source_is_refused_rather_than_quoted(db):
    order = get_order_for_customer(db, order_id="#W1005", customer_id=OWNER)
    with pytest.raises(ValueError, match="payment source"):
        assess_cancellation(
            order_user_id=order.customer_id,
            requesting_user_id=OWNER,
            status=order.status,
            reason="no longer needed",
            original_payment_source=order.original_payment_source,
        )


def test_a_cancelled_order_is_refused_before_its_payment_source_matters(db):
    order = get_order_for_customer(db, order_id="#W1004", customer_id=OWNER)
    assert assess_cancellation(
        order_user_id=order.customer_id,
        requesting_user_id=OWNER,
        status=order.status,
        reason="no longer needed",
        original_payment_source=order.original_payment_source,
    ) == (Decision.NOT_PENDING, RefundTiming.NONE)


def test_the_sandbox_survives_reopening(tmp_path, source_file):
    path = tmp_path / "reopened.db"
    first = open_db(path)
    init_db(first)
    import_orders(first, source_file)
    first.close()

    second = open_db(path)
    try:
        order = get_order_for_customer(second, order_id="#W1001", customer_id=OWNER)
        assert order.status == "pending"
    finally:
        second.close()


def test_reimporting_restores_a_row_that_changed(db, source_file):
    # Once cancellations are written, a re-import has to reset the sandbox to
    # the source file rather than keep the stale row.
    db.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = '#W1001'")

    import_orders(db, source_file)

    order = get_order_for_customer(db, order_id="#W1001", customer_id=OWNER)
    assert order.status == "pending"


def test_a_missing_source_file_names_the_fetch_script(db, tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts/fetch_data.sh"):
        import_orders(db, tmp_path / "never_fetched.json")


def test_committing_one_proposal_twice_keeps_the_first_timestamp(db):
    # workflow.py replays a committed proposal before reaching here, so this
    # guard is the second line of defence. Tested directly, or it is decoration.
    save_proposal(
        db,
        proposal_id="p",
        customer_id=OWNER,
        order_id="#W1001",
        reason="no longer needed",
        refund="five_to_seven_business_days",
    )

    # Count order writes, not just the timestamp: the first version updated the
    # order before checking the guard, so a retry wrote the order twice.
    db.execute("CREATE TABLE order_writes (order_id TEXT)")
    db.executescript(
        "CREATE TRIGGER count_order_writes AFTER UPDATE ON orders "
        "BEGIN INSERT INTO order_writes VALUES (NEW.order_id); END"
    )

    assert commit_cancellation(
        db, proposal_id="p", order_id="#W1001", committed_at="first"
    ) is True
    assert commit_cancellation(
        db, proposal_id="p", order_id="#W1001", committed_at="second"
    ) is False

    stored = load_proposal_for_customer(db, proposal_id="p", customer_id=OWNER)
    assert stored.committed_at == "first"
    assert db.execute("SELECT COUNT(*) FROM order_writes").fetchone()[0] == 1


def test_a_proposal_cannot_cancel_an_order_it_does_not_name(db):
    # The helper takes both ids, so a caller that mismatches them would
    # otherwise stamp one proposal while cancelling an unrelated order.
    save_proposal(
        db,
        proposal_id="p",
        customer_id=OWNER,
        order_id="#W1001",
        reason="no longer needed",
        refund="five_to_seven_business_days",
    )

    committed = commit_cancellation(
        db, proposal_id="p", order_id="#W1002", committed_at="whenever"
    )

    assert committed is False
    assert load_proposal_for_customer(
        db, proposal_id="p", customer_id=OWNER
    ).committed_at is None
    assert get_order_for_customer(db, order_id="#W1002", customer_id=OWNER).status == (
        "pending"
    )


def test_a_path_with_a_stray_space_is_quoted_in_the_error(db):
    # " data/retail" is a different directory from "data/retail". The quotes
    # are the only thing that makes the typo visible.
    with pytest.raises(FileNotFoundError, match=r"' data/retail/db\.json'"):
        import_orders(db, " data/retail/db.json")
