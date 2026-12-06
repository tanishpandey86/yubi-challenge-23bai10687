from __future__ import annotations
import numpy as np


def markouts(res, horizon: int = 5) -> dict:
    """Volume-weighted avg markout per counterparty, in ticks per unit.
    Positive = mid moved in our favour after the fill; negative = we were picked off."""
    acc: dict = {}
    mid = res.mid
    for t, side, px, qty, who in res.pf.fills:
        j = min(t + horizon, len(mid) - 1)
        sign = 1 if side == "B" else -1
        s, q = acc.get(who, (0.0, 0))
        acc[who] = (s + sign * (mid[j] - px) * qty, q + qty)
    return {w: s / q for w, (s, q) in acc.items()}


def volumes(res) -> dict:
    out: dict = {}
    for _, _, _, qty, who in res.pf.fills:
        out[who] = out.get(who, 0) + qty
    return out


def summary(res) -> dict:
    eq = np.array(res.equity, dtype=float)
    d = np.diff(eq)
    sd = d.std()
    return {
        "final_pnl": float(eq[-1]),
        "sharpe": float(d.mean() / sd * np.sqrt(len(d))) if sd > 0 else 0.0,
        "max_drawdown": float((np.maximum.accumulate(eq) - eq).max()),
        "final_inventory": res.pf.inventory,
        "max_abs_inventory": res.pf.max_abs_inventory,
        "n_fills": len(res.pf.fills),
    }