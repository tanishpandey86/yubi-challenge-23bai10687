from __future__ import annotations
from dataclasses import dataclass


@dataclass
class RiskLimits:
    max_inventory: int = 30       # hard |inventory| ceiling (units)
    max_drawdown: float = 1500.0  # kill-switch trigger (PnL units)
    cooldown: int = 25            # steps to stay out after a trigger

    def room(self, inventory: int) -> tuple:
        """Max qty we may still BUY / SELL without ever breaching the ceiling."""
        return (max(0, self.max_inventory - inventory),
                max(0, self.max_inventory + inventory))


class KillSwitch:
    """Pulls all quotes after a drawdown breach, then re-arms after a cooldown."""

    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.peak = None
        self.resume_at = -1
        self.triggers = 0

    def active(self, t: int, equity: float) -> bool:
        if t < self.resume_at:
            return True
        if self.peak is None or t == self.resume_at:
            self.peak = equity
        self.peak = max(self.peak, equity)
        if self.peak - equity > self.limits.max_drawdown:
            self.resume_at = t + self.limits.cooldown
            self.triggers += 1
            return True
        return False