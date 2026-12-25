#!/usr/bin/env python3
"""SOL Wave2 — causal breakout + washout-rider paper bot (bars-replay/v1).

Three sleeves, all strictly causal (only bars already delivered):
  * Breakout sleeve: names pressing their 24h high with EMA5>EMA16 and
    positive volatility-normalised momentum; winners may be pyramided.
  * Washout sleeve: names dislocated >=10% below their 36h high with a
    washed-out RSI whose tape has stopped falling (dip rider).
  * Anchor sleeve: SOL/JITOSOL/WETH ballast while their trend is intact.
A breadth + median-momentum regime gate with asymmetric hysteresis sets
total exposure (full / half / defensive cash), so the book sits in cash
when the tape is weak instead of rotating momentum blindly. Stops,
trailing exits, stale-position cuts and an equity drawdown brake bound
the downside; a pacer guarantees the minimum-trade guardrail without
churn. Long-only, deterministic, stdlib only.
"""
import json
import math
import sys

ANCHORS = ("SOL", "JITOSOL", "WETH")
MAX_NAMES = 6
MAX_WEIGHT = 0.24          # stay safely under the 25%/name cap
MAX_EXPOSURE = 0.97
TOTAL_BARS = 72            # bars-forward-72h scored window
NO_NEW_BUY_BAR = 68
SLIPPAGE_BPS = 200


def ema(values, span):
    if not values:
        return 0.0
    k = 2.0 / (span + 1.0)
    out = values[0]
    for v in values[1:]:
        out += k * (v - out)
    return out


def rsi(closes, span=14):
    if len(closes) < span + 1:
        return 50.0
    gains = losses = 0.0
    for i in range(len(closes) - span, len(closes)):
        d = closes[i] - closes[i - 1]
        if d > 0:
            gains += d
        else:
            losses -= d
    if losses == 0:
        return 100.0
    rs = (gains / span) / (losses / span)
    return 100.0 - 100.0 / (1.0 + rs)


def median(values):
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class Bot:
    def __init__(self):
        self.symbols = []            # universe order from hello
        self.price_scale = {}
        self.qty_scale = {}
        self.quote_scale = 6
        self.warmup = 0
        self.min_notional = 1_000_000
        self.closes = {}             # sym -> [close prices, float]
        self.highs = {}
        self.lows = {}
        self.peak_since_entry = {}   # sym -> highest close while held
        self.entry_bar = {}          # sym -> scored-bar index first held
        self.last_buy_bar = {}
        self.last_sell_bar = {}
        self.filled_trades = 0
        self.pending = 0
        self.equity_peak = 0.0
        self.risk_on = None          # regime state, hysteresis below
        self.flattened_for_dd = False

    # -- protocol ---------------------------------------------------------
    def on_hello(self, msg):
        self.quote_scale = int((msg.get("capital") or {}).get("quote_scale", 6))
        self.warmup = int(msg.get("warmup_bars") or 0)
        fees = msg.get("fees") or {}
        try:
            self.min_notional = int(fees.get("min_notional_quote_units") or 1_000_000)
        except (TypeError, ValueError):
            self.min_notional = 1_000_000
        for s in msg.get("symbols") or []:
            sym = s.get("symbol")
            if not sym:
                continue
            self.symbols.append(sym)
            self.price_scale[sym] = int(s.get("price_scale", 6))
            self.qty_scale[sym] = int(s.get("qty_scale", 6))
            self.closes[sym] = []
            self.highs[sym] = []
            self.lows[sym] = []

    def _price(self, sym, raw):
        try:
            return int(raw) / (10 ** self.price_scale.get(sym, 6))
        except (TypeError, ValueError):
            return 0.0

    def on_batch(self, msg):
        seq = int(msg.get("seq", 0))
        bar = seq - self.warmup            # scored-bar index (may be <0)
        for b in msg.get("bars") or []:
            sym = b.get("symbol")
            if sym not in self.closes:
                if not sym:
                    continue
                self.symbols.append(sym)
                self.price_scale.setdefault(sym, 6)
                self.qty_scale.setdefault(sym, 6)
                self.closes[sym] = []
                self.highs[sym] = []
                self.lows[sym] = []
            c = self._price(sym, b.get("c"))
            if c > 0:
                self.closes[sym].append(c)
                self.highs[sym].append(self._price(sym, b.get("h")) or c)
                self.lows[sym].append(self._price(sym, b.get("l")) or c)
        for f in msg.get("fills") or []:
            cid = str(f.get("client_id", ""))
            if f.get("status") == "filled" and not cid.startswith("_"):
                self.filled_trades += 1
        self.pending = 0
        if bar < 0:                        # warm-up: trading closed
            return {"type": "reply", "seq": seq, "orders": []}
        orders = self.decide(msg, bar)
        self.pending = len(orders)
        return {"type": "reply", "seq": seq, "orders": orders}

    # -- features ---------------------------------------------------------
    def features(self, sym):
        cs = self.closes[sym]
        if len(cs) < 8:
            return None
        c = cs[-1]
        def mom(n):
            return c / cs[-1 - n] - 1.0 if len(cs) > n and cs[-1 - n] > 0 else 0.0
        rets = [cs[i] / cs[i - 1] - 1.0 for i in range(max(1, len(cs) - 12), len(cs))
                if cs[i - 1] > 0]
        vol = math.sqrt(sum(r * r for r in rets) / len(rets)) if rets else 0.01
        hi24 = max(self.highs[sym][-24:])
        hi36 = max(self.highs[sym][-36:])
        return {
            "c": c, "ema5": ema(cs[-40:], 5), "ema16": ema(cs[-60:], 16),
            "mom6": mom(6), "mom12": mom(12), "mom24": mom(24),
            "vol": max(vol, 0.0015),
            "near_hi24": c / hi24 if hi24 > 0 else 0.0,
            "dd36": c / hi36 - 1.0 if hi36 > 0 else 0.0,
            "rsi": rsi(cs),
            "last_ret": cs[-1] / cs[-2] - 1.0 if cs[-2] > 0 else 0.0,
            "prev_ret": cs[-2] / cs[-3] - 1.0 if len(cs) > 2 and cs[-3] > 0 else 0.0,
            "lo3": min(self.lows[sym][-3:]),
        }

    # -- decision ---------------------------------------------------------
    def decide(self, msg, bar):
        acct = msg.get("account") or {}
        q = 10 ** self.quote_scale
        try:
            cash = int(acct.get("cash_quote_units") or 0) / q
            equity = int(acct.get("equity_quote_units") or 0) / q
        except (TypeError, ValueError):
            return []
        if equity <= 0:
            equity = cash
        if equity <= 0:
            return []
        self.equity_peak = max(self.equity_peak, equity)
        dd = 1.0 - equity / self.equity_peak if self.equity_peak > 0 else 0.0

        feats = {}
        for sym in self.symbols:
            f = self.features(sym)
            if f:
                feats[sym] = f
        if not feats:
            return []

        # current positions: value + average cost price
        pos = {}
        for p in acct.get("positions") or []:
            sym = p.get("symbol")
            if sym not in feats:
                continue
            try:
                qty_units = int(p.get("qty") or 0)
                cost = int(p.get("cost_quote_units") or 0) / q
            except (TypeError, ValueError):
                continue
            qty = qty_units / (10 ** self.qty_scale.get(sym, 6))
            if qty <= 0:
                continue
            pos[sym] = {"qty_units": qty_units, "qty": qty,
                        "value": qty * feats[sym]["c"],
                        "avg": cost / qty if qty > 0 else feats[sym]["c"]}
            if sym not in self.entry_bar:
                self.entry_bar[sym] = bar
                self.peak_since_entry[sym] = feats[sym]["c"]
            self.peak_since_entry[sym] = max(
                self.peak_since_entry.get(sym, feats[sym]["c"]), feats[sym]["c"])
        for sym in list(self.entry_bar):
            if sym not in pos:
                del self.entry_bar[sym]
                self.peak_since_entry.pop(sym, None)

        # regime gate: breadth + median momentum, asymmetric hysteresis
        breadth = sum(1 for f in feats.values() if f["c"] > f["ema16"]) / len(feats)
        med_mom = median([f["mom12"] for f in feats.values()])
        if self.risk_on is None:
            self.risk_on = breadth >= 0.43 and med_mom > -0.01
        elif self.risk_on and (breadth <= 0.29 or med_mom < -0.025):
            self.risk_on = False
        elif not self.risk_on and breadth >= 0.57 and med_mom > -0.002:
            self.risk_on = True
        if self.risk_on:
            exposure = MAX_EXPOSURE
        elif breadth >= 0.43 and med_mom > -0.02:
            exposure = 0.55
        else:
            exposure = 0.22
        if dd > 0.10:
            exposure *= 0.55
        if dd > 0.16:
            exposure = min(exposure, 0.25)

        # sleeve candidates -> raw scores
        cand = {}   # sym -> (score, sleeve)
        for sym, f in feats.items():
            vn_mom = f["mom12"] / (f["vol"] * math.sqrt(12))
            breakout = (f["near_hi24"] >= 0.985 and f["ema5"] > f["ema16"]
                        and f["mom6"] > 0 and vn_mom > 0.15)
            if breakout:
                score = 1.0 + min(vn_mom, 2.0) + 8.0 * (f["near_hi24"] - 0.985)
                cand[sym] = (score, "breakout")
                continue
            continuation = (f["near_hi24"] >= 0.92 and f["ema5"] > f["ema16"]
                            and f["mom12"] > 0 and vn_mom > 0.05)
            if continuation:
                cand[sym] = (0.75 + min(vn_mom, 1.5) * 0.5, "breakout")
                continue
            washout = (f["dd36"] <= -0.10 and f["rsi"] <= 40
                       and f["last_ret"] >= -0.002 and f["c"] > f["lo3"])
            if washout:
                score = 0.8 + min(-f["dd36"], 0.35) * 3.0 + (40 - f["rsi"]) / 60.0
                cand[sym] = (score, "washout")
                continue
            if sym in ANCHORS and f["ema5"] >= f["ema16"] * 0.995 and f["mom24"] > -0.02:
                cand[sym] = (0.72, "anchor")
        if not self.risk_on and exposure <= 0.22:
            cand = {s: v for s, v in cand.items() if v[1] in ("washout", "anchor")}
            for s in list(cand):
                if cand[s][1] == "anchor":
                    cand[s] = (cand[s][0] * 0.6, "anchor")

        # pacer: guarantee >=8 filled trades without churn
        trades = self.filled_trades
        if bar >= 44 and trades < 8 and bar < NO_NEW_BUY_BAR:
            ranked = sorted(feats, key=lambda s: (-feats[s]["mom12"], s))
            for sym in ranked:
                if sym not in cand and feats[sym]["mom12"] > -0.03:
                    cand[sym] = (0.5, "anchor")
                    break

        # target weights: score-proportional, sleeve + name caps
        ranked = sorted(cand.items(), key=lambda kv: (-kv[1][0], kv[0]))[:MAX_NAMES]
        sleeve_cap = {"breakout": 0.72, "washout": 0.38, "anchor": 0.32}
        targets = {}
        total_score = sum(math.sqrt(v[0]) for _, v in ranked) or 1.0
        for sym, (score, sleeve) in ranked:
            w = exposure * math.sqrt(score) / total_score
            targets[sym] = min(w, MAX_WEIGHT, sleeve_cap[sleeve])
        # redistribute leftover from capped names, deterministically
        for _ in range(4):
            leftover = exposure - sum(targets.values())
            if leftover <= 0.005:
                break
            progressed = False
            for sym, (score, sleeve) in ranked:
                room = min(MAX_WEIGHT, sleeve_cap[sleeve]) - targets[sym]
                add = min(room, leftover)
                if add > 0.001:
                    targets[sym] += add
                    leftover -= add
                    progressed = True
            if not progressed:
                break
        # hold winners: a held name still qualifying is never trimmed
        # just because score rotation moved its target weight.
        for sym in pos:
            if sym in targets:
                cur_w = pos[sym]["value"] / equity
                targets[sym] = max(targets[sym], min(cur_w, MAX_WEIGHT))

        orders = []
        seq = int(msg.get("seq", 0))

        def sell(sym, fraction):
            p = pos[sym]
            qty_units = p["qty_units"] if fraction >= 0.999 else int(p["qty_units"] * fraction)
            if qty_units <= 0:
                return
            orders.append({"side": "sell", "client_id": f"s{seq}-{len(orders)}-{sym}",
                           "symbol": sym, "qty": str(qty_units),
                           "max_slippage_bps": SLIPPAGE_BPS})
            self.last_sell_bar[sym] = bar

        # hard exits first: stop, trailing, stale, drawdown brake
        exited = set()
        for sym in sorted(pos):
            f, p = feats[sym], pos[sym]
            pnl = f["c"] / p["avg"] - 1.0 if p["avg"] > 0 else 0.0
            peak = self.peak_since_entry.get(sym, f["c"])
            held = bar - self.entry_bar.get(sym, bar)
            reason = None
            if dd > 0.20 and not self.flattened_for_dd:
                reason = "dd_brake"
            elif pnl <= -0.065:
                reason = "stop"
            elif peak / p["avg"] - 1.0 > 0.04 and f["c"] < peak * 0.952:
                reason = "trailing"
            elif held >= 24 and pnl < 0.004 and sym not in targets:
                reason = "stale"
            if reason:
                sell(sym, 1.0)
                exited.add(sym)
        if dd > 0.20:
            self.flattened_for_dd = True
            return orders[:16]

        # trims toward target (only meaningful moves: fee-aware spacing)
        for sym in sorted(pos):
            if sym in exited:
                continue
            cur_w = pos[sym]["value"] / equity
            tgt_w = targets.get(sym, 0.0)
            if cur_w - tgt_w > 0.11 and bar - self.last_sell_bar.get(sym, -99) >= 4:
                sell(sym, min(1.0, (cur_w - tgt_w) / cur_w))

        # buys toward target
        if bar < NO_NEW_BUY_BAR:
            spent = 0.0
            for sym, tgt_w in sorted(targets.items(), key=lambda kv: (-kv[1], kv[0])):
                if sym in exited or len(orders) >= 14:
                    continue
                cur_val = pos[sym]["value"] if sym in pos else 0.0
                diff = tgt_w * equity - cur_val
                band = 0.03 if bar < 6 else 0.06
                if diff < max(band * equity, self.min_notional / q):
                    continue
                since = bar - self.last_buy_bar.get(sym, -99)
                pyramiding = (sym in pos and feats[sym]["c"] > pos[sym]["avg"] * 1.02
                              and diff > 0.08 * equity)
                if since < 6 and bar >= 6 and not pyramiding:
                    continue
                room = MAX_WEIGHT * equity - cur_val
                notional = min(diff, room, (cash - spent) * 0.995)
                units = int(notional * q)
                if units < self.min_notional:
                    continue
                orders.append({"side": "buy", "client_id": f"b{seq}-{len(orders)}-{sym}",
                               "symbol": sym, "notional_quote_units": str(units),
                               "max_slippage_bps": SLIPPAGE_BPS})
                spent += notional
                self.last_buy_bar[sym] = bar

        # last-resort pacer: still short of 8 trades late in the window
        if bar >= 58 and trades + len(orders) < 8 and bar < NO_NEW_BUY_BAR and not orders:
            for sym in sorted(feats, key=lambda s: (-feats[s]["mom12"], s)):
                if sym in pos and bar - self.last_sell_bar.get(sym, -99) >= 4:
                    sell(sym, 0.5)
                    break
                if sym not in pos and cash > 0.06 * equity:
                    units = int(0.05 * equity * q)
                    if units >= self.min_notional:
                        orders.append({"side": "buy",
                                       "client_id": f"p{seq}-{len(orders)}-{sym}",
                                       "symbol": sym,
                                       "notional_quote_units": str(units),
                                       "max_slippage_bps": SLIPPAGE_BPS})
                        self.last_buy_bar[sym] = bar
                    break
        return orders[:16]


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(msg, dict):
            continue
        kind = msg.get("type")
        try:
            if kind == "hello":
                bot.on_hello(msg)
            elif kind == "batch":
                reply = bot.on_batch(msg)
                out.write(json.dumps(reply, separators=(",", ":")) + "\n")
                out.flush()
            elif kind == "done":
                break
        except Exception:
            if kind == "batch":
                try:
                    seq = int(msg.get("seq", 0))
                except (TypeError, ValueError):
                    seq = 0
                out.write(json.dumps({"type": "reply", "seq": seq, "orders": []},
                                     separators=(",", ":")) + "\n")
                out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
