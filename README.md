# SOL Wave2 — Breakout + Washout Rider

[![make.fun bounty](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-e74995a9.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-e74995a9)
[![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-e74995a9/iqbalrebel27/sol-wave2-1225/rank.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-e74995a9)
[![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-e74995a9/iqbalrebel27/sol-wave2-1225/reward.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-e74995a9)

A causal, long-only paper-trading bot for the make.fun Solana 1h bars
forward-72h template (7 symbols, $10,000, net PnL vs buy-and-hold).
Stdlib-only Python, deterministic, NDJSON `agent-fun/bars-replay/v1`.

## Strategy

Three sleeves, all computed only from bars already delivered:

- **Breakout sleeve** — names pressing their 24h high with EMA5 > EMA16
  and positive volatility-normalised momentum; winners may be pyramided,
  and a held name that still qualifies is never trimmed by score rotation.
- **Washout sleeve** — names dislocated at least 10% below their 36h high
  with a washed-out RSI (≤ 40) whose tape has stopped falling: a causal
  dip rider, not a fitted schedule.
- **Anchor sleeve** — SOL / JITOSOL / WETH ballast while their trend holds.

A breadth + median-momentum regime gate with asymmetric hysteresis sets
total exposure (97% risk-on / 55% neutral / 22% defensive), so the book
holds cash when the tape is weak instead of rotating momentum blindly.
Weights are score-proportional (square-root softened), capped at 24% per
name, at most 6 names. Risk controls: −6.5% stop, trailing exit after a
>4% peak gain, stale-position cut, and an equity drawdown brake that
halves exposure past −10% and flattens past −20% (guardrail is 25%).
Fee-aware rebalance bands and per-name spacing limit churn; a pacer
guarantees the 8-trade minimum; no new buys after bar 68 of 72.

## Run

```sh
python3 main.py   # reads hello/batch NDJSON on stdin, writes reply NDJSON
```
