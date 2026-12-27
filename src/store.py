"""The order sandbox: tau2-bench records loaded into SQLite.

Only the fields the cancellation flow needs are stored. Items, addresses and
fulfilments stay in the source file until something asks for them.
"""

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id                TEXT PRIMARY KEY,
    customer_id             TEXT NOT NULL,
    status                  TEXT NOT NULL,
    -- Empty when the source file's payment does not resolve to a method the
    -- owner holds. assess_cancellation refuses a pending order with a blank
    -- source, and a non-pending one never reaches that check.
    original_payment_source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_by_customer ON orders (customer_id);

CREATE TABLE IF NOT EXISTS cancellation_proposals (
    proposal_id  TEXT PRIMARY KEY,
    customer_id  TEXT NOT NULL,
    order_id     TEXT NOT NULL REFERENCES orders (order_id),
    reason       TEXT NOT NULL,
    -- The refund quoted when the proposal was made. Confirmation reassesses
    -- the order and refuses when this no longer holds.
    refund       TEXT NOT NULL,
    -- NULL until confirmed. Set once, so a retry replays instead of writing
    -- a second cancellation.
    committed_at TEXT
);
"""


@dataclass(frozen=True)
class Order:
    order_id: str
    customer_id: str
    status: str
    original_payment_source: str


def open_db(path: str | Path) -> sqlite3.Connection:
    """Open the sandbox, leaving transaction control to the caller."""
    # isolation_level=None stops sqlite3 opening transactions on our behalf, so
    # workflow.py can wrap a read and its write in one BEGIN IMMEDIATE.
    db = sqlite3.connect(path, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    return db


def init_db(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA)


def import_orders(db: sqlite3.Connection, source_path: str | Path) -> int:
    """Load orders from a tau2-bench db.json. Returns the number stored."""
    try:
        raw = json.loads(Path(source_path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        # The tests build their own fixtures, so this only fires when someone
        # runs the agent before fetching the source data.
        # Quoted, so a stray leading space in config.yaml is visible rather
        # than invisible in the message that reports the path.
        raise FileNotFoundError(
            f"{str(source_path)!r} is missing. Run scripts/fetch_data.sh to "
            "download the tau2-bench retail data."
        ) from None
    users = raw["users"]
    rows = [
        (
            order["order_id"],
            order["user_id"],
            order["status"],
            _original_payment_source(order, users),
        )
        for order in raw["orders"].values()
    ]
    # REPLACE so re-importing the same file is safe and leaves no duplicates.
    db.executemany("INSERT OR REPLACE INTO orders VALUES (?, ?, ?, ?)", rows)
    return len(rows)


def get_order_for_customer(
    db: sqlite3.Connection, *, order_id: str, customer_id: str
) -> Order | None:
    """Return the order only when this customer owns it.

    A missing order and another customer's order both return None, so a caller
    cannot tell them apart and probe for order ids that exist.
    """
    row = db.execute(
        "SELECT * FROM orders WHERE order_id = ? AND customer_id = ?",
        (order_id, customer_id),
    ).fetchone()
    if row is None:
        return None
    return Order(
        order_id=row["order_id"],
        customer_id=row["customer_id"],
        status=row["status"],
        original_payment_source=row["original_payment_source"],
    )


def _original_payment_source(order: dict, users: dict) -> str:
    """Follow an order's original payment to the owner's payment method.

    Cancelled orders carry a refund entry beside the payment, so the
    transaction type decides which one counts.
    """
    methods = users.get(order["user_id"], {}).get("payment_methods", {})
    for entry in order.get("payment_history", []):
        if entry.get("transaction_type") != "payment":
            continue
        method = methods.get(entry.get("payment_method_id"))
        if method:
            return method.get("source", "")
    return ""


@dataclass(frozen=True)
class CancellationProposal:
    proposal_id: str
    customer_id: str
    order_id: str
    reason: str
    refund: str
    committed_at: str | None


def save_proposal(
    db: sqlite3.Connection,
    *,
    proposal_id: str,
    customer_id: str,
    order_id: str,
    reason: str,
    refund: str,
) -> None:
    db.execute(
        "INSERT INTO cancellation_proposals "
        "(proposal_id, customer_id, order_id, reason, refund, committed_at) "
        "VALUES (?, ?, ?, ?, ?, NULL)",
        (proposal_id, customer_id, order_id, reason, refund),
    )


def load_proposal_for_customer(
    db: sqlite3.Connection, *, proposal_id: str, customer_id: str
) -> CancellationProposal | None:
    """Return the proposal only when this customer raised it."""
    row = db.execute(
        "SELECT * FROM cancellation_proposals "
        "WHERE proposal_id = ? AND customer_id = ?",
        (proposal_id, customer_id),
    ).fetchone()
    if row is None:
        return None
    return CancellationProposal(
        proposal_id=row["proposal_id"],
        customer_id=row["customer_id"],
        order_id=row["order_id"],
        reason=row["reason"],
        refund=row["refund"],
        committed_at=row["committed_at"],
    )


def commit_cancellation(
    db: sqlite3.Connection, *, proposal_id: str, order_id: str, committed_at: str
) -> bool:
    """Cancel the order and stamp the proposal, once.

    Returns True when this call committed, False when the proposal was already
    committed and nothing changed. The caller owns the transaction, so both
    statements land together or not at all.
    """
    # Stamping the proposal is the gate. It runs first and matches only an
    # uncommitted row for this exact order, so a second call writes neither the
    # stamp nor the order, and a mismatched pair cancels nothing.
    stamped = db.execute(
        "UPDATE cancellation_proposals SET committed_at = ? "
        "WHERE proposal_id = ? AND order_id = ? AND committed_at IS NULL",
        (committed_at, proposal_id, order_id),
    )
    if stamped.rowcount == 0:
        return False

    db.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
    return True
