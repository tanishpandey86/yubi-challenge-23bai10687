from mm.agent import NaiveAgent
from mm.metrics import markouts
from mm.sim import SimConfig, Simulator


def run(seed=1, steps=3000):
    return Simulator(SimConfig(seed=seed, steps=steps)).run(NaiveAgent())


def test_deterministic_given_seed():
    assert run(3).equity == run(3).equity


def test_different_seeds_differ():
    assert run(3).equity != run(4).equity


def test_accounting_reconciles():
    res = run()
    signed = lambda s: 1 if s == "B" else -1
    assert res.pf.inventory == sum(signed(s) * q for _, s, _, q, _ in res.pf.fills)
    assert res.pf.cash == -sum(signed(s) * p * q for _, s, p, q, _ in res.pf.fills)
    assert res.equity[-1] == res.pf.cash + res.pf.inventory * res.mid[-1]


def test_naive_agent_is_picked_off_by_informed_flow():
    m = markouts(run(steps=5000))
    assert m["NOISE"] > 0          # uninformed flow is profitable
    assert m["INFORMED"] < 0       # toxic flow is adverse selection