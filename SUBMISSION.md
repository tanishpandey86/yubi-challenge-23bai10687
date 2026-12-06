# Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** Tanish Pandey
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI10687
**GitHub Repository Link:** https://github.com/tanishpandey86/yubi-challenge-23bai10687
**Target Commit Hash:** `de6ac225dad59e76688c13954a12e1a4a90b9b2f` (code commit; the frozen SHA sent to the coordinator differs only by this file)

## 1. Problem Definition
Quote two-sided liquidity continuously and earn the spread from uninformed flow, without being systematically picked off by informed (toxic) flow, while keeping inventory and drawdown bounded.

## 2. Solution Approach with usecase
1. Each step the agent sees the book (best bid/ask, mid) and its own fills.
2. It updates a volatility estimate and a signed fill-flow signal.
3. It computes a reservation price and spread, then cancel/replaces a bid and an ask.
4. Quote sizes are capped by remaining inventory room; a drawdown kill switch pulls quotes.

**Trade-offs:** (a) Toxicity is inferred from own signed flow (observable on any venue) instead of counterparty IDs or a trained classifier. (b) Cancel/replace each step removes stale-quote risk but loses queue priority. (c) Maker-only: never crosses. (d) About 27% lower PnL for about 57x lower drawdown.

## 3. User Interface
None required. `python -m mm.run` prints a CLI report.

## 4. System Architecture & Technical Approach
**Formulation.** Latent fair value v follows a random walk plus news jumps. A background LP quotes around a stale v (3 steps old). Noise traders trade randomly; informed traders trade only when quotes are on the wrong side of v.

Avellaneda–Stoikov: reservation r = mid + β·f − q·γ·σ², half-spread = max(h_min, ½(γσ² + (2/γ)·ln(1+γ/k)) + λ|f|). Here f = ρ·f + signed fill qty (ρ=0.6), σ² is an EWMA of mid changes, and q is inventory. Parameters: γ=0.1, k=1.5, β=0.5, λ=1, h_min=1.5, size 3.

**Data structures.** Price-level dict of deques plus lazy-deletion heaps give price-time priority, amortised O(1) best price and O(log P) for a new level. Prices are integer ticks to avoid float drift.

## 5. Invariants, Concurrency & Edge Conditions
- |inventory| ≤ limit by construction: quoted size ≤ remaining room and all quotes are cancelled every step.
- The agent never crosses the book (zero aggressive fills).
- No over-fill or double-fill; no self-trade; a crossing order never rests.
- Cash and inventory reconcile exactly (integer arithmetic); runs are deterministic per seed.
- The kill switch triggers on drawdown and re-arms after a cooldown.

**Tested edge cases:** zero/negative quantity, float prices, empty book side, double cancel, 20,000-order fuzz, a stress regime (3x informed rate, 15% jump probability, 8–20 tick jumps), unseen seeds.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.12, numpy 1.26.4, single core; 5,000 steps per run; mean of 20 unseen seeds (100–119), parameters tuned on seeds 0–19. Sharpe is a unit-less per-run ratio from a toy simulator: compare relatively only.

| Scenario | Agent | PnL | Sharpe | Max DD | Max inv | Informed markout |
|---|---|---|---|---|---|---|
| Normal | Naive | 11,680 | 2.6 | 4,623 | 108 | −4.02 |
| Normal | AS + defense | 8,514 | 24.5 | 80 | 9.4 | −3.17 |
| Stress | Naive | −17,142 | −0.3 | 41,251 | 152 | −8.06 |
| Stress | AS + defense | −11,195 | −12.3 | 11,247 | 6.8 | −6.32 |

Agent decision latency over 20,000 calls: p50 4.4 µs, p99 9.2 µs, p99.9 39.4 µs. Order book: about 409k orders/s. Full run completes in about 13 s.

## 7. Trade-Off Analysis & Scalability Limits
**Trade-offs:** lower PnL for much lower risk; a simple interpretable signal over a learned one; Python clarity over raw speed.

**Known limitation:** under stress the agent still loses money (less than the baseline), though the inventory bound holds. The flow signal lags, so the first pick-off after a jump is unavoidable.

**At 10x scale:** bottlenecks are the single-threaded Python book and re-posting every quote each step. Remediation: amend only on a one-tick move, port the book to Rust/C++, shard per instrument, add book-imbalance and jump-detector features, and shrink size when |f| is high.

## 8. AI Assistance Audit Log
**Tools:** Claude (Anthropic) for scaffolding, code drafts and tuning scripts; all output run and verified locally.

1. **Vacuous test.** The first draft of the fuzz test ended with `resting <= submitted - 2*filled or resting >= 0`, which is always true because of the `or`. Diagnosis: code review of the assertion. Fix: the exact conservation bound `0 <= resting <= submitted - 2*filled` (each fill consumes taker and maker quantity), verified over 30 seeds.
2. **Weak adversary.** The initial simulator defaults made informed flow only about 1% of volume (71 vs 7,058 units), so the baseline never suffered adverse selection. Diagnosis: per-counterparty volume and markout attribution. Fix: raised jump and arrival rates to about 8% informed share.