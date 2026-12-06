from . import bench
from .agent import ASAgent, NaiveAgent
from .metrics import markouts, summary, volumes
from .sim import SimConfig, Simulator


def show(name: str, res) -> None:
    s = summary(res)
    print(f"\n== {name} ==")
    print(f"  PnL {s['final_pnl']:>10,.0f} | Sharpe {s['sharpe']:>6.2f} | "
          f"MaxDD {s['max_drawdown']:>8,.0f} | max|inv| {s['max_abs_inventory']:>4} | fills {s['n_fills']}")
    print("  volume:", volumes(res))
    print("  markout (ticks/unit, h=5):", {k: round(v, 2) for k, v in markouts(res).items()})


def main() -> None:
    cfg = SimConfig(seed=7)
    show("Naive baseline", Simulator(cfg).run(NaiveAgent()))
    show("Avellaneda-Stoikov + toxicity defense", Simulator(cfg).run(ASAgent()))
    bench.main()


if __name__ == "__main__":
    main()