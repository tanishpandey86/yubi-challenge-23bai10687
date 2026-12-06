from __future__ import annotations

import math

from .book import OrderBook
from .portfolio import Portfolio
from .risk import KillSwitch, RiskLimits


class NaiveAgent:
    """Baseline: fixed spread around mid, fixed size, no risk control."""

    def __init__(self, half_spread: int = 2, qty: int = 2) -> None:
        self.hs = half_spread
        self.qty = qty

    def quote(self, t: int, book: OrderBook, pf: Portfolio) -> list:
        m = book.mid()
        if m is None:
            return []
        bid = int(round(m - self.hs))
        ask = int(round(m + self.hs))
        if bid >= ask:
            ask = bid + 1
        return [("B", bid, self.qty), ("S", ask, self.qty)]


class ASAgent:
    """Avellaneda-Stoikov quoting + order-flow toxicity defense + hard risk limits.

    reservation = (mid + beta*flow) - inventory * gamma * var
    half-spread = max(min_half, AS optimal half-spread + lam*|flow|)
    flow        = EWMA of signed fills (+ = customers net BUYING from us)
    """

    def __init__(self, gamma=0.1, k=1.5, base_qty=3, beta=0.5, lam=1.0,
                 flow_decay=0.6, vol_decay=0.95, min_half=1.5,
                 limits: RiskLimits | None = None) -> None:
        self.gamma, self.k, self.base_qty = gamma, k, base_qty
        self.beta, self.lam = beta, lam
        self.flow_decay, self.vol_decay, self.min_half = flow_decay, vol_decay, min_half
        self.limits = limits or RiskLimits()
        self.kill = KillSwitch(self.limits)
        self.var, self.flow, self.last_mid, self._seen = 0.25, 0.0, None, 0

    def _update_state(self, m: float, pf: Portfolio) -> None:
        if self.last_mid is not None:
            r = m - self.last_mid
            self.var = self.vol_decay * self.var + (1 - self.vol_decay) * r * r
        self.last_mid = m
        self.var = max(self.var, 0.05)
        new = pf.fills[self._seen:]
        self._seen = len(pf.fills)
        self.flow = self.flow_decay * self.flow + sum(
            q if side == "S" else -q for _, side, _, q, _ in new)

    def quote(self, t: int, book: OrderBook, pf: Portfolio) -> list:
        m = book.mid()
        if m is None:
            return []
        self._update_state(m, pf)
        if self.kill.active(t, pf.equity(m)):
            return []

        q = pf.inventory
        fair = m + self.beta * self.flow
        reservation = fair - q * self.gamma * self.var
        as_half = 0.5 * (self.gamma * self.var
                         + (2 / self.gamma) * math.log(1 + self.gamma / self.k))
        half = max(self.min_half, as_half + self.lam * abs(self.flow))

        bid = math.floor(reservation - half)
        ask = math.ceil(reservation + half)
        bb, ba = book.best_bid(), book.best_ask()
        if ba is not None:
            bid = min(bid, ba - 1)          # never cross: we only ever make
        if bb is not None:
            ask = max(ask, bb + 1)
        bid = max(bid, 1)
        if bid >= ask:
            ask = bid + 1

        room_buy, room_sell = self.limits.room(q)
        out = []
        if room_buy > 0:
            out.append(("B", bid, min(self.base_qty, room_buy)))
        if room_sell > 0:
            out.append(("S", ask, min(self.base_qty, room_sell)))
        return out