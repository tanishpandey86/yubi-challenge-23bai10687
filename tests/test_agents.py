import pytest
from mm.agent import ASAgent, NaiveAgent
from mm.book import OrderBook
from mm.metrics import summary
from mm.portfolio import Portfolio
from mm.risk import KillSwitch, RiskLimits
from mm.sim import SimConfig, Simulator

SEEDS = [101, 102, 103, 104, 105]            # out-of-sample: never used for tuning
STRESS = dict(informed_rate=3.0, jump_prob=0.15, jump_size=(8, 20), sigma=1.5)


@pytest.mark.parametrize("cfg", [dict(), STRESS], ids=["normal", "stress"])
@pytest.mark.parametrize("seed", SEEDS)
def test_inventory_ceiling_never_breached(seed, cfg):
    limits = RiskLimits(max_inventory=25)
    res = Simulator(SimConfig(seed=seed, **cfg)).run(ASAgent(limits=limits))
    assert res.pf.max_abs_inventory <= 25


@pytest.mark.parametrize("seed", SEEDS)
def test_agent_never_crosses_the_book(seed):
    res = Simulator(SimConfig(seed=seed, **STRESS)).run(ASAgent())
    assert all(who != "TAKE" for *_, who in res.pf.fills)   # pure maker, no self-aggression


def test_accounting_reconciles_under_stress():
    res = Simulator(SimConfig(seed=9, **STRESS)).run(ASAgent())
    sgn = lambda s: 1 if s == "B" else -1
    assert res.pf.inventory == sum(sgn(s) * q for _, s, _, q, _ in res.pf.fills)
    assert res.pf.cash == -sum(sgn(s) * p * q for _, s, p, q, _ in res.pf.fills)


def test_quotes_are_valid_ticks():
    b = OrderBook()
    b.submit("BG", "B", 997, 10); b.submit("BG", "S", 1003, 10)
    (_, bid, _), (_, ask, _) = ASAgent().quote(0, b, Portfolio())
    assert isinstance(bid, int) and isinstance(ask, int) and 0 < bid < ask


def test_inventory_skew_direction():
    """Long inventory -> quotes shift down (to sell); short -> shift up."""
    def quotes(inv):
        b = OrderBook(); b.submit("BG", "B", 997, 10); b.submit("BG", "S", 1003, 10)
        pf = Portfolio(); pf.inventory = inv
        return {s: p for s, p, _ in ASAgent(gamma=0.5).quote(0, b, pf)}
    assert quotes(20)["S"] <= quotes(0)["S"] <= quotes(-20)["S"]
    assert quotes(20)["B"] <= quotes(0)["B"] <= quotes(-20)["B"]


def test_kill_switch_triggers_and_rearms():
    ks = KillSwitch(RiskLimits(max_drawdown=100, cooldown=5))
    assert ks.active(0, 0.0) is False
    assert ks.active(1, -150.0) is True                      # breach
    assert all(ks.active(t, -150.0) for t in range(2, 6))    # cooldown
    assert ks.active(6, -150.0) is False                     # re-armed with fresh peak
    assert ks.triggers == 1


def test_kill_switch_fires_end_to_end():
    agent = ASAgent(limits=RiskLimits(max_drawdown=20, cooldown=50))
    Simulator(SimConfig(seed=3, **STRESS)).run(agent)
    assert agent.kill.triggers >= 1


@pytest.mark.parametrize("seed", SEEDS)
def test_defended_agent_beats_naive_on_risk(seed):
    cfg = SimConfig(seed=seed)
    naive = summary(Simulator(cfg).run(NaiveAgent()))
    ours = summary(Simulator(cfg).run(ASAgent()))
    assert ours["max_abs_inventory"] < naive["max_abs_inventory"]
    assert ours["max_drawdown"] < naive["max_drawdown"]
    assert ours["sharpe"] > naive["sharpe"]