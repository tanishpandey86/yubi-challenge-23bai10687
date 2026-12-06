# Yubi Challenge – Problem 3: Adversarial Market-Making Agent

Market-making agent (Avellaneda–Stoikov quoting + order-flow toxicity defense + hard risk limits), tested in a local limit-order-book simulator with noise and informed traders.

## Run (one command, ~15 s)

    make run
    # or without make:
    docker build -t yubi-mm . && docker run --rm yubi-mm

Prints a naive-vs-defended comparison, a 20-seed out-of-sample benchmark (normal and stress), agent latency percentiles and order-book throughput.

## Tests

    make test        # or: pytest -q

## Execution flow

1. `sim.py` evolves a hidden fair value (random walk + news jumps).
2. A background LP quotes around a stale fair value; the agent then quotes.
3. Noise and informed traders send immediate-or-cancel orders into `book.py`.
4. Fills update `portfolio.py`; `agent.py` reads them as a signed flow signal.
5. `risk.py` caps inventory and trips a drawdown kill switch; `metrics.py` / `bench.py` report results.

## Layout

    src/mm/book.py       price-time priority order book (integer ticks)
    src/mm/sim.py        simulator and flow generators
    src/mm/agent.py      NaiveAgent baseline, ASAgent
    src/mm/risk.py       inventory ceiling, kill switch
    src/mm/metrics.py    PnL, Sharpe, drawdown, markouts
    src/mm/bench.py      benchmarks
    tests/               unit, edge-case and invariant tests

Dependencies are pinned in `requirements.txt` (numpy 1.26.4, pytest 8.2.2). See `SUBMISSION.md` for the full write-up.