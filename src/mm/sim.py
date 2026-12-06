from __future__ import annotations
from dataclasses import dataclass
from math import ceil, floor
from typing import Protocol

import numpy as np

from .book import OrderBook
from .portfolio import Portfolio

AGENT = "AGENT"


class Agent(Protocol):
    def quote(self, t: int, book: OrderBook, pf: Portfolio) -> list: ...


@dataclass
class SimConfig:
    steps: int = 5000
    seed: int = 0
    start_price: int = 1000
    sigma: float = 0.4            # fair-value random-walk std per step (ticks)
    jump_prob: float = 0.05       # news arrival probability per step
    jump_size: tuple = (4, 8)     # jump magnitude range (ticks)
    bg_half_spread: int = 3
    bg_qty: int = 10
    bg_lag: int = 3               # background LP quotes off a STALE fair value
    noise_rate: float = 1.0       # avg noise orders per step
    informed_rate: float = 1.0    # avg informed orders per step
    max_qty: int = 3


@dataclass
class Result:
    pf: Portfolio
    mid: list
    fv: list
    equity: list


class Simulator:
    def __init__(self, cfg: SimConfig | None = None) -> None:
        self.cfg = cfg or SimConfig()

    @staticmethod
    def _ioc(book, owner, side, price, qty):
        """Immediate-or-cancel: match what we can, never rest."""
        oid, fills = book.submit(owner, side, price, qty)
        book.cancel(oid)
        return fills

    @staticmethod
    def _record(pf, t, fills):
        for f in fills:
            if f.maker == AGENT:
                pf.on_fill(t, "S" if f.side == "B" else "B", f.price, f.qty, f.taker)
            elif f.taker == AGENT:
                pf.on_fill(t, f.side, f.price, f.qty, "TAKE")

    def run(self, agent: Agent) -> Result:
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        book, pf = OrderBook(), Portfolio()
        v = float(c.start_price)
        fv, mids, equity = [], [], []
        live = []                      # order ids of AGENT + BG quotes
        last_mid = v

        for t in range(c.steps):
            # 1. latent fair value: random walk + occasional news jumps
            v += rng.normal(0, c.sigma)
            if rng.random() < c.jump_prob:
                v += rng.choice([-1, 1]) * int(rng.integers(c.jump_size[0], c.jump_size[1] + 1))
            v = max(v, 50.0)
            fv.append(v)

            # 2. cancel last step's quotes
            for oid in live:
                book.cancel(oid)
            live = []

            # 3. background liquidity provider quotes around a stale value
            ref = round(fv[max(0, t - c.bg_lag)])
            for side, px in (("B", ref - c.bg_half_spread), ("S", ref + c.bg_half_spread)):
                oid, _ = book.submit("BG", side, px, c.bg_qty)
                live.append(oid)

            # 4. our agent quotes
            for side, px, qty in agent.quote(t, book, pf):
                oid, fills = book.submit(AGENT, side, int(px), int(qty))
                live.append(oid)
                self._record(pf, t, fills)

            # 5. order flow: noise (uninformed) and informed (toxic)
            for _ in range(rng.poisson(c.noise_rate)):
                side = "B" if rng.random() < 0.5 else "S"
                qty = int(rng.integers(1, c.max_qty + 1))
                px = 10**9 if side == "B" else 1
                self._record(pf, t, self._ioc(book, "NOISE", side, px, qty))

            for _ in range(rng.poisson(c.informed_rate)):
                m = book.mid()
                m = last_mid if m is None else m
                if abs(v - m) < 0.5:
                    continue
                side = "B" if v > m else "S"
                px = floor(v) if side == "B" else ceil(v)   # only hits quotes better than fair value
                qty = int(rng.integers(1, c.max_qty + 1))
                self._record(pf, t, self._ioc(book, "INFORMED", side, px, qty))

            # 6. mark to market
            m = book.mid()
            if m is None:
                m = last_mid
            last_mid = m
            mids.append(m)
            equity.append(pf.equity(m))

        return Result(pf, mids, fv, equity)