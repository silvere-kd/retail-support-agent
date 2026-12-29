from pathlib import Path
from tools import load_db, get_order_status

DB_PATH = Path("data/retail/db.json")

EXISTING_ORDER = "#W2611340"
CORRECT_CUSTOMER = "james_li_5688"
WRONG_CUSTOMER = "ava_moore_2033"
NONEXISTING_ORDER = "#W0000000"


db = load_db(DB_PATH)

def test_existing_order_and_correct_customer():
    assert get_order_status(db, EXISTING_ORDER, CORRECT_CUSTOMER) == {"order_id": EXISTING_ORDER, "status": "processed"}

def test_existing_order_and_wrong_customer():
    assert get_order_status(db, EXISTING_ORDER, WRONG_CUSTOMER) is None

def test_nonexisting_order():
    assert get_order_status(db, NONEXISTING_ORDER, CORRECT_CUSTOMER) is None

def test_order_id_without_hash():
    order_id = EXISTING_ORDER.removeprefix("#")
    assert get_order_status(db, order_id, CORRECT_CUSTOMER) == {"order_id": EXISTING_ORDER, "status": "processed"}
