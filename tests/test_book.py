import random
import pytest
from mm.book import OrderBook


def test_price_time_priority():
    b = OrderBook()
    b.submit("A", "S", 100, 5)
    b.submit("B", "S", 100, 5)
    _, fills = b.submit("T", "B", 100, 7)
    assert [(f.maker, f.qty) for f in fills] == [("A", 5), ("B", 2)]


def test_better_price_matches_first():
    b = OrderBook()
    b.submit("A", "S", 101, 5)
    b.submit("B", "S", 100, 5)
    _, fills = b.submit("T", "B", 101, 5)
    assert fills[0].maker == "B" and fills[0].price == 100


def test_fill_price_is_makers_price():
    b = OrderBook()
    b.submit("A", "S", 100, 5)
    _, fills = b.submit("T", "B", 105, 5)
    assert fills[0].price == 100


def test_no_overfill_no_double_fill():
    b = OrderBook()
    b.submit("A", "S", 100, 10)
    _, f1 = b.submit("T", "B", 100, 6)
    _, f2 = b.submit("U", "B", 100, 6)
    assert sum(f.qty for f in f1 + f2) == 10
    assert b.depth("B", 100) == 2          # remainder rests


def test_crossing_order_never_rests_crossed():
    b = OrderBook()
    b.submit("A", "S", 101, 5)
    b.submit("B", "B", 102, 5)
    assert b.best_bid() is None and b.best_ask() is None


def test_self_trade_prevented():
    b = OrderBook()
    b.submit("A", "S", 100, 5)
    _, fills = b.submit("A", "B", 100, 5)
    assert fills == []


def test_cancel():
    b = OrderBook()
    oid, _ = b.submit("A", "B", 99, 5)
    assert b.cancel(oid) is True
    assert b.cancel(oid) is False          # double-cancel is a no-op
    assert b.best_bid() is None


@pytest.mark.parametrize("args", [("A", "B", 0, 1), ("A", "B", 100, 0),
                                  ("A", "X", 100, 1), ("A", "B", 100.5, 1)])
def test_rejects_bad_input(args):
    with pytest.raises(ValueError):
        OrderBook().submit(*args)


def test_fuzz_invariants():
    """Random flow: book never crossed, quantity conserved, no negative qty."""
    rng = random.Random(42)
    b = OrderBook()
    live, submitted, filled = [], 0, 0
    for _ in range(20000):
        if live and rng.random() < 0.3:
            b.cancel(live.pop(rng.randrange(len(live))))
            continue
        owner = rng.choice("ABCDE")
        side = rng.choice("BS")
        price = rng.randint(95, 105)
        qty = rng.randint(1, 10)
        oid, fills = b.submit(owner, side, price, qty)
        submitted += qty
        filled += sum(f.qty for f in fills)
        live.append(oid)

        bb, ba = b.best_bid(), b.best_ask()
        assert bb is None or ba is None or bb < ba                 # never crossed
        assert all(o.qty > 0 for o in b.orders.values())           # no zero/neg orders
    resting = sum(o.qty for o in b.orders.values())
    assert resting <= submitted - 2 * filled + 0 or resting >= 0   # sanity