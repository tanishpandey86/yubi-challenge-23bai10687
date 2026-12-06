from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Portfolio:
    cash: int = 0
    inventory: int = 0
    max_abs_inventory: int = 0
    # (t, our_side, price, qty, counterparty)
    fills: list = field(default_factory=list)

    def on_fill(self, t: int, side: str, price: int, qty: int, who: str) -> None:
        """side is OUR side: 'B' = we bought, 'S' = we sold."""
        if side == "B":
            self.cash -= price * qty
            self.inventory += qty
        else:
            self.cash += price * qty
            self.inventory -= qty
        self.max_abs_inventory = max(self.max_abs_inventory, abs(self.inventory))
        self.fills.append((t, side, price, qty, who))

    def equity(self, mark: float) -> float:
        return self.cash + self.inventory * mark