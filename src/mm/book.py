from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import heapq
import itertools


@dataclass
class Order:
    oid: int
    owner: str
    side: str      # "B" or "S"
    price: int     # integer ticks (no float drift)
    qty: int


@dataclass(frozen=True)
class Fill:
    taker: str
    maker: str
    side: str      # taker's side
    price: int     # always the maker's resting price
    qty: int
    maker_oid: int


class OrderBook:
    """Limit order book with price-time priority."""

    def __init__(self) -> None:
        self.bids: dict[int, deque[Order]] = {}
        self.asks: dict[int, deque[Order]] = {}
        self._bid_heap: list[int] = []   # max-heap via negation
        self._ask_heap: list[int] = []
        self.orders: dict[int, Order] = {}
        self._ids = itertools.count(1)

    # ---- top of book ----
    def best_bid(self) -> int | None:
        while self._bid_heap and -self._bid_heap[0] not in self.bids:
            heapq.heappop(self._bid_heap)
        return -self._bid_heap[0] if self._bid_heap else None

    def best_ask(self) -> int | None:
        while self._ask_heap and self._ask_heap[0] not in self.asks:
            heapq.heappop(self._ask_heap)
        return self._ask_heap[0] if self._ask_heap else None

    def mid(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (b + a) / 2

    def depth(self, side: str, price: int) -> int:
        book = self.bids if side == "B" else self.asks
        return sum(o.qty for o in book.get(price, ()))

    # ---- order entry ----
    def submit(self, owner: str, side: str, price: int, qty: int) -> tuple[int, list[Fill]]:
        if side not in ("B", "S"):
            raise ValueError("side must be 'B' or 'S'")
        if not (isinstance(price, int) and isinstance(qty, int)) or price <= 0 or qty <= 0:
            raise ValueError("price and qty must be positive integers")

        oid = next(self._ids)
        fills: list[Fill] = []
        opposite = self.asks if side == "B" else self.bids

        while qty > 0:
            best = self.best_ask() if side == "B" else self.best_bid()
            if best is None:
                break
            if (side == "B" and best > price) or (side == "S" and best < price):
                break
            queue = opposite[best]
            while queue and qty > 0:
                maker = queue[0]
                if maker.owner == owner:        # self-trade prevention: drop resting order
                    queue.popleft()
                    self.orders.pop(maker.oid, None)
                    continue
                traded = min(qty, maker.qty)
                maker.qty -= traded
                qty -= traded
                fills.append(Fill(owner, maker.owner, side, best, traded, maker.oid))
                if maker.qty == 0:
                    queue.popleft()
                    self.orders.pop(maker.oid, None)
            if not queue:
                del opposite[best]

        if qty > 0:
            self._rest(Order(oid, owner, side, price, qty))
        return oid, fills

    def _rest(self, o: Order) -> None:
        book, heap = (self.bids, self._bid_heap) if o.side == "B" else (self.asks, self._ask_heap)
        if o.price not in book:
            book[o.price] = deque()
            heapq.heappush(heap, -o.price if o.side == "B" else o.price)
        book[o.price].append(o)
        self.orders[o.oid] = o

    def cancel(self, oid: int) -> bool:
        o = self.orders.pop(oid, None)
        if o is None:
            return False
        book = self.bids if o.side == "B" else self.asks
        queue = book.get(o.price)
        if queue is not None:
            queue.remove(o)
            if not queue:
                del book[o.price]
        return True