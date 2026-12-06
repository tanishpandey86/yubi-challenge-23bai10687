from __future__ import annotations

import random
import time

import numpy as np

from .agent import ASAgent, NaiveAgent
from .book import OrderBook
from .metrics import markouts, summary
from .sim import SimConfig, Simulator

SEEDS = range(100, 120)      # out-of-sample: never used for tuning
SCENARIOS = {
    "normal": {},
    "stress": dict(informed_rate=3.0, jump_prob=0.15, jump_size=(8, 20), sigma=1.5),
}


def compare() -> None:
    print(f"\n== Benchmark: mean over {len(SEEDS)} unseen seeds, 5000 steps each ==")
    print(f"{'scenario':<8} {'agent':<6} {'PnL':>10} {'Sharpe':>8} {'MaxDD':>9} {'max|inv|':>9} {'INF mkout':>10}")
    for name, cfg in SCENARIOS.items():
        for label, make in (("naive", NaiveAgent), ("AS", ASAgent)):
            rows = []
            for s in SEEDS:
                res = Simulator(SimConfig(seed=s, **cfg)).run(make())
                m, mo = summary(res), markouts(res)
                rows.append([m["final_pnl"], m["sharpe"], m["max_drawdown"],
                             m["max_abs_inventory"], mo.get("INFORMED", 0.0)])
            a = np.mean(rows, axis=0)
            print(f"{name:<8} {label:<6} {a[0]:>10,.0f} {a[1]:>8.1f} {a[2]:>9,.0f} {a[3]:>9.1f} {a[4]:>10.2f}")


class _Timed:
    def __init__(self, inner) -> None:
        self.inner, self.lat = inner, []

    def quote(self, t, book, pf):
        t0 = time.perf_counter()
        out = self.inner.quote(t, book, pf)
        self.lat.append((time.perf_counter() - t0) * 1e6)
        return out


def latency() -> None:
    agent = _Timed(ASAgent())
    Simulator(SimConfig(seed=1, steps=20000)).run(agent)
    p = np.percentile(agent.lat, [50, 99, 99.9])
    print(f"\n== Agent decision latency (us, {len(agent.lat):,} quote calls) ==")
    print(f"p50 {p[0]:.1f} | p99 {p[1]:.1f} | p99.9 {p[2]:.1f}")


def throughput(n: int = 200_000) -> None:
    rng, b = random.Random(0), OrderBook()
    t0 = time.perf_counter()
    for _ in range(n):
        b.submit(rng.choice("ABCD"), rng.choice("BS"), rng.randint(990, 1010), rng.randint(1, 5))
    dt = time.perf_counter() - t0
    print(f"\n== Order book throughput ==\n{n / dt:,.0f} orders/sec ({n:,} random orders, {dt:.2f}s)")


def main() -> None:
    compare()
    latency()
    throughput()


if __name__ == "__main__":
    main()