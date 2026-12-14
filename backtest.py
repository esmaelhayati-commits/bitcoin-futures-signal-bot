"""
backtest.py - backtest of the REAL bot strategy.

It imports analyze_fibo_strategy / LEVERAGE from strategy.py, so the signal logic is
exactly the code the bot runs. The input given to the strategy mirrors bot.py:
  - last 230 x 1h candles (the last one is a placeholder for the still-forming candle)
  - last 70 x 4h candles (the last one is a placeholder for the still-forming candle)
so the 4h EMA50 is warmed up on the same 70 candles as in live.

Portfolio rules mirror bot.py: shared balance, max 3 open positions, 4h cooldown per symbol,
4% risk, margin cap 45% of free balance, fee 0.06%, TP1 closes half and moves SL to entry.

Pessimistic assumptions: SL is checked before TP inside a candle, the breakeven stop after
TP1 is active from the NEXT candle, stop exits are gap-aware and pay slippage.

Run:    python backtest.py
Smoke:  python backtest.py --synthetic    (random data, only checks that the code runs)
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

from strategy import analyze_fibo_strategy, LEVERAGE

# ============================ CONFIG ============================
INITIAL_BALANCE = 100.0
FEE_RATE = 0.0006
SLIPPAGE = 0.0003          # on entry fill and on stop-loss exits
MAX_OPEN = 3
MARGIN_CAP = 0.45
COOLDOWN_MS = 4 * 3600 * 1000

DAYS = int(os.getenv("BT_DAYS", "365"))
OOS_DAYS = int(os.getenv("BT_OOS_DAYS", "30"))

N1 = 229                   # closed 1h candles given to the strategy (+1 forming = 230, like bot.py)
N4 = 69                    # closed 4h candles given to the strategy (+1 forming = 70, like bot.py)

H1 = 3600 * 1000
H4 = 4 * H1
COLS = ["timestamp", "open", "high", "low", "close", "volume"]

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT",
]

# name, risk per trade, side filter (None = both)
SCENARIOS = [
    ("BOT as is (risk 4%)", 0.04, None),
    ("BOT, risk 2%",        0.02, None),
    ("BOT, LONG only",      0.04, "LONG"),
    ("BOT, SHORT only",     0.04, "SHORT"),
]

SYNTHETIC = "--synthetic" in sys.argv


# ============================ DATA ============================
def fetch_ohlcv_days(ex, symbol, tf, days):
    tf_ms = H1 if tf == "1h" else H4
    now = ex.milliseconds()
    since = now - days * 24 * H1
    rows, fails = [], 0
    while since < now:
        try:
            batch = ex.fetch_ohlcv(symbol, timeframe=tf, since=since, limit=1000)
            fails = 0
        except Exception as e:
            fails += 1
            print(f"  fetch error {symbol} {tf}: {e}", flush=True)
            if fails > 3:
                break
            time.sleep(1.5)
            continue
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1][0] + 1
        if nxt <= since:
            break
        since = nxt
        if batch[-1][0] >= now - tf_ms:
            break
        time.sleep(0.1)
    df = pd.DataFrame(rows, columns=COLS)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    if len(df) and df["timestamp"].iloc[-1] + tf_ms > now:   # drop the forming candle
        df = df.iloc[:-1].reset_index(drop=True)
    return df


def synthetic_df(tf_ms, n, seed, start_ts):
    rng = np.random.default_rng(seed)
    vol = 0.006 if tf_ms == H1 else 0.012
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    wick = np.abs(rng.normal(0, vol * 0.6, n))
    return pd.DataFrame({
        "timestamp": start_ts + np.arange(n) * tf_ms, "open": open_,
        "high": np.maximum(open_, close) * (1 + wick),
        "low": np.minimum(open_, close) * (1 - wick),
        "close": close, "volume": 1.0})


def make_df(a, lo, hi, step):
    """Closed candles a[lo:hi] plus one placeholder 'forming' candle (flat at the last close),
    so the strategy (which reads iloc[-2]) sees what it sees live, without any future data."""
    block = a[lo:hi]
    last = block[-1]
    c = last[4]
    dummy = np.array([[last[0] + step, c, c, c, c, 0.0]])
    return pd.DataFrame(np.vstack([block, dummy]), columns=COLS)


def trend_array(a1, a4):
    """4h trend (+1 UP / -1 DOWN / 0 unknown) at the close of each 1h candle, closed 4h candles only.
    Used only by the edge study as a baseline (full-history EMA50)."""
    close4 = a4[:, 4]
    ema = pd.Series(close4).ewm(span=50, adjust=False).mean().to_numpy()
    m = np.searchsorted(a4[:, 0] + H4, a1[:, 0] + H1, side="right")
    last = np.clip(m - 1, 0, None)
    tr = np.zeros(len(a1), dtype=int)
    ok = m >= 60
    tr[ok & (close4[last] > ema[last])] = 1
    tr[ok & (close4[last] <= ema[last])] = -1
    return tr


def compute_signals(a1, a4):
    """Run the real strategy once per closed 1h candle. Signals do not depend on the
    portfolio, so they are computed once and reused by every scenario."""
    close_times4 = a4[:, 0] + H4
    sigs = {}
    for s in range(N1 - 1, len(a1)):
        T = a1[s, 0] + H1                                   # moment candle s closes
        m = int(np.searchsorted(close_times4, T, side="right"))   # closed 4h candles at T
        if m < N4:
            continue
        df1 = make_df(a1, s + 1 - N1, s + 1, H1)
        df4 = make_df(a4, m - N4, m, H4)
        sig = analyze_fibo_strategy(df1, df4)
        if sig:
            sigs[int(a1[s, 0])] = sig
    return sigs


def load_data():
    ex = None
    if not SYNTHETIC:
        import ccxt
        ex = ccxt.xt({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    data = {}
    print(f"Fetching {DAYS}d of 1h/4h data for {len(SYMBOLS)} symbols...", flush=True)
    t0 = time.time()
    for k, sym in enumerate(SYMBOLS):
        if SYNTHETIC:
            now = int(time.time() * 1000) // H4 * H4
            n1, n4 = (DAYS + 12) * 24, (DAYS + 20) * 6
            df1 = synthetic_df(H1, n1, k, now - n1 * H1)
            df4 = synthetic_df(H4, n4, 100 + k, now - n4 * H4)
        else:
            df1 = fetch_ohlcv_days(ex, sym, "1h", DAYS + 12)
            df4 = fetch_ohlcv_days(ex, sym, "4h", DAYS + 20)
        if len(df1) < N1 + 50 or len(df4) < N4 + 10:
            print(f"  {sym}: not enough data (1h={len(df1)}, 4h={len(df4)}) -> skipped", flush=True)
            continue
        gaps1 = int((np.diff(df1["timestamp"].to_numpy()) != H1).sum())
        gaps4 = int((np.diff(df4["timestamp"].to_numpy()) != H4).sum())
        a1 = df1[COLS].to_numpy(dtype=float)
        a4 = df4[COLS].to_numpy(dtype=float)
        sigs = compute_signals(a1, a4)
        nl = sum(1 for x in sigs.values() if x["side"] == "LONG")
        print(f"  {sym}: 1h={len(df1)} (gaps {gaps1}) | 4h={len(df4)} (gaps {gaps4}) | "
              f"signals: {nl} LONG / {len(sigs) - nl} SHORT", flush=True)
        ts = a1[:, 0].astype(np.int64)
        data[sym] = {"ts": ts, "open": a1[:, 1], "high": a1[:, 2], "low": a1[:, 3], "close": a1[:, 4],
                     "idx": {int(t): i for i, t in enumerate(ts)}, "sigs": sigs,
                     "trend": trend_array(a1, a4)}
    print(f"Data + signals ready in {time.time() - t0:.0f}s", flush=True)
    return data


# ============================ SIMULATION ============================
def simulate(data, timeline, risk_pct, side_only):
    balance = INITIAL_BALANCE
    open_pos, trades, last_open = [], [], {}
    peak, max_dd = balance, 0.0

    for t in timeline:
        # ---------- 1) manage open positions on candle t ----------
        still = []
        for p in open_pos:
            d = data[p["sym"]]
            j = d["idx"].get(t)
            if j is None:
                still.append(p)
                continue
            o, hi, lo = d["open"][j], d["high"][j], d["low"][j]
            is_long = p["side"] == "LONG"
            res = None

            if is_long and lo <= p["sl"]:
                px = min(p["sl"], o) * (1 - SLIPPAGE)
                res = (px, "LIQ" if px <= p["liq"] else ("STOP_AFTER_TP1" if p["tp1_hit"] else "SL"))
            elif (not is_long) and hi >= p["sl"]:
                px = max(p["sl"], o) * (1 + SLIPPAGE)
                res = (px, "LIQ" if px >= p["liq"] else ("STOP_AFTER_TP1" if p["tp1_hit"] else "SL"))
            else:
                hit_tp1 = (hi >= p["tp1"]) if is_long else (lo <= p["tp1"])
                if (not p["tp1_hit"]) and hit_tp1:
                    half = p["margin"] * 0.5 * LEVERAGE
                    gain = ((p["tp1"] - p["entry"]) / p["entry"]) if is_long else ((p["entry"] - p["tp1"]) / p["entry"])
                    pnl_h = gain * half - half * FEE_RATE
                    balance += pnl_h
                    p["realized"] += pnl_h
                    p["margin"] *= 0.5
                    p["sl"] = p["entry"]          # breakeven stop, active from the NEXT candle
                    p["tp1_hit"] = True
                hit_tp2 = (hi >= p["tp2"]) if is_long else (lo <= p["tp2"])
                if p["tp1_hit"] and hit_tp2:
                    res = (p["tp2"], "TP2")

            if res is None:
                still.append(p)
                continue

            px, reason = res
            rn = p["margin"] * LEVERAGE
            if reason == "LIQ":
                pnl = -p["margin"]
            else:
                gain = ((px - p["entry"]) / p["entry"]) if is_long else ((p["entry"] - px) / p["entry"])
                pnl = gain * rn - rn * FEE_RATE
            balance += pnl
            net = p["realized"] + pnl - p["open_fee"]
            trades.append({"sym": p["sym"], "side": p["side"], "t_open": p["t_open"], "t_close": t,
                           "reason": reason, "net": net, "r": net / p["risk_amt"]})
        open_pos = still

        # ---------- 2) new signals on the candle that just closed ----------
        free = balance - sum(p["margin"] for p in open_pos)
        if len(open_pos) < MAX_OPEN and free > 5.0:
            for sym in SYMBOLS:
                if len(open_pos) >= MAX_OPEN:
                    break
                d = data.get(sym)
                if d is None:
                    continue
                sig = d["sigs"].get(t)
                if not sig or (side_only and sig["side"] != side_only):
                    continue
                if any(p["sym"] == sym for p in open_pos):
                    continue
                if t - last_open.get(sym, -10 ** 18) < COOLDOWN_MS:
                    continue

                is_long = sig["side"] == "LONG"
                fill = sig["entry"] * (1 + SLIPPAGE) if is_long else sig["entry"] * (1 - SLIPPAGE)
                sl_pct = abs(sig["sl"] - fill) / fill
                if sl_pct <= 0:
                    continue
                free = balance - sum(p["margin"] for p in open_pos)
                margin = round(min((balance * risk_pct / sl_pct) / LEVERAGE, free * MARGIN_CAP), 2)
                if margin < 1.0:
                    continue
                fee = round(margin * LEVERAGE * FEE_RATE, 4)
                if free < margin + fee:
                    continue

                balance = round(balance - fee, 4)
                open_pos.append({
                    "sym": sym, "side": sig["side"], "entry": fill, "sl": sig["sl"],
                    "tp1": sig["tp1"], "tp2": sig["tp2"], "liq": sig["liq"],
                    "margin": margin, "open_fee": fee, "risk_amt": margin * LEVERAGE * sl_pct,
                    "tp1_hit": False, "realized": 0.0, "t_open": t,
                })
                last_open[sym] = t

        # ---------- 3) mark-to-market equity and drawdown ----------
        unreal = 0.0
        for p in open_pos:
            d = data[p["sym"]]
            j = d["idx"].get(t)
            if j is None:
                continue
            c = d["close"][j]
            g = ((c - p["entry"]) / p["entry"]) if p["side"] == "LONG" else ((p["entry"] - c) / p["entry"])
            unreal += g * p["margin"] * LEVERAGE
        eq = balance + unreal
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100)
        if balance <= 5.0:
            break

    return {"balance": balance, "trades": trades, "max_dd": max_dd, "open_left": len(open_pos)}


# ============================ REPORT ============================
def stats(trades):
    n = len(trades)
    if n == 0:
        return None
    nets = np.array([x["net"] for x in trades])
    rs = np.array([x["r"] for x in trades])
    gw, gl = nets[nets > 0].sum(), -nets[nets < 0].sum()
    c = Counter(x["reason"] for x in trades)
    return {"n": n, "win": (nets > 0).mean() * 100, "avg_r": rs.mean(), "sum_r": rs.sum(),
            "pf": (gw / gl) if gl > 0 else float("inf"),
            "sl": c["SL"], "be": c["STOP_AFTER_TP1"], "tp2": c["TP2"], "liq": c["LIQ"]}


def fmt(label, s):
    if s is None:
        return f"  {label:<10} no trades"
    pf = "inf" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (f"  {label:<10} n={s['n']:<4} win={s['win']:.1f}% avgR={s['avg_r']:+.2f} sumR={s['sum_r']:+.1f} "
            f"PF={pf} | SL {s['sl']} / stop-after-TP1 {s['be']} / TP2 {s['tp2']} / LIQ {s['liq']}")


def side_line(trades):
    out = []
    for side in ("LONG", "SHORT"):
        sub = [x for x in trades if x["side"] == side]
        out.append(f"{side}: n={len(sub)} sumR={sum(x['r'] for x in sub):+.1f}")
    return "  " + " | ".join(out)


def send_tg(text):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    try:
        import requests
        url = "https://" + "api." + "telegram.org/bot" + tok + "/sendMessage"
        for i in range(0, len(text), 3800):
            requests.post(url, data={"chat_id": chat, "text": text[i:i + 3800]}, timeout=15)
    except Exception as e:
        print(f"TG error: {e}", flush=True)


# ============================ EDGE STUDY ============================
def bracket_R(d, s, side, sl_pct, horizon=240):
    """Gross R (no fees) of the bot's exit scheme starting at the close of candle s:
    SL = -1R | TP1 at 1.8R closes half, then stop at entry | TP2 at 3R. Pessimistic: stop checked first."""
    c, hi_a, lo_a = d["close"], d["high"], d["low"]
    n = len(c)
    if s + 1 >= n:
        return None
    sgn = 1 if side == "LONG" else -1
    e = c[s]
    sl = e * (1 - sgn * sl_pct)
    tp1 = e * (1 + sgn * sl_pct * 1.8)
    tp2 = e * (1 + sgn * sl_pct * 3.0)
    tp1_hit = False
    end = min(n, s + 1 + horizon)
    for j in range(s + 1, end):
        hi, lo = hi_a[j], lo_a[j]
        if (lo <= sl) if sgn == 1 else (hi >= sl):
            return (0.9 if tp1_hit else -1.0), tp1_hit
        if not tp1_hit and ((hi >= tp1) if sgn == 1 else (lo <= tp1)):
            tp1_hit = True
        if tp1_hit and ((hi >= tp2) if sgn == 1 else (lo <= tp2)):
            return 2.4, True
    mtm = sgn * (c[end - 1] - e) / (e * sl_pct)           # unresolved: mark to market
    return (0.9 + 0.5 * mtm if tp1_hit else mtm), tp1_hit


def measure(d, s, side, sl_pct):
    r = bracket_R(d, s, side, sl_pct)
    if r is None:
        return None
    g, tp1 = r
    sgn = 1 if side == "LONG" else -1
    e = d["close"][s]
    out = {"side": side, "g": g, "net": g - 2 * FEE_RATE / sl_pct, "tp1": 1.0 if tp1 else 0.0}
    for h in (12, 24):
        out[f"f{h}"] = sgn * (d["close"][s + h] - e) / (e * sl_pct) if s + h < len(d["close"]) else np.nan
    return out


def edge_study(data, K=20, seed=0):
    """Do the strategy's signals beat random entries taken in the same 4h trend direction,
    with the same side and the same stop distance? Results are in R (stop distance = 1R)."""
    rng = np.random.default_rng(seed)
    rows = {"SIGNAL": [], "BASELINE": []}
    for sym, d in data.items():
        n = len(d["close"])
        pools = {}
        for t in (1, -1):
            idx = np.where(d["trend"] == t)[0]
            pools[t] = idx[(idx >= N1 - 1) & (idx < n - 2)]
        for ts_, sig in d["sigs"].items():
            s = d["idx"][ts_]
            sl_pct = abs(sig["sl"] - sig["entry"]) / sig["entry"]
            m = measure(d, s, sig["side"], sl_pct)
            if m is None:
                continue
            rows["SIGNAL"].append(m)
            pool = pools[1 if sig["side"] == "LONG" else -1]
            if len(pool) == 0:
                continue
            for j in rng.choice(pool, size=min(K, len(pool)), replace=False):
                mb = measure(d, int(j), sig["side"], sl_pct)
                if mb is not None:
                    rows["BASELINE"].append(mb)

    def agg(lst, key):
        v = np.array([x[key] for x in lst], dtype=float)
        v = v[~np.isnan(v)]
        return (v.mean(), v.std() / np.sqrt(len(v))) if len(v) > 1 else (np.nan, np.nan)

    out = ["\nEDGE STUDY (R = stop distance; gross = before fees; net = after 0.06% fees; no slippage)"]
    for side in (None, "LONG", "SHORT"):
        label = side or "ALL"
        out.append(f"  [{label}]")
        res = {}
        for name in ("SIGNAL", "BASELINE"):
            lst = [x for x in rows[name] if side is None or x["side"] == side]
            res[name] = {k: agg(lst, k) for k in ("g", "net", "tp1", "f12", "f24")}
            g, net, tp1 = res[name]["g"], res[name]["net"], res[name]["tp1"]
            f12, f24 = res[name]["f12"], res[name]["f24"]
            out.append(f"    {name:<9} n={len(lst):<5} gross {g[0]:+.3f}R (±{g[1]:.3f}) | net {net[0]:+.3f}R | "
                       f"TP1 hit {tp1[0] * 100:.1f}% | fwd12h {f12[0]:+.3f}R | fwd24h {f24[0]:+.3f}R")
        dg = res["SIGNAL"]["g"][0] - res["BASELINE"]["g"][0]
        se = np.sqrt(res["SIGNAL"]["g"][1] ** 2 + res["BASELINE"]["g"][1] ** 2)
        out.append(f"    signal minus baseline (gross): {dg:+.3f}R  (~{dg / se if se > 0 else float('nan'):+.1f} std errors)")
    return out


def main():
    data = load_data()
    if not data:
        print("No data loaded.")
        return

    timeline = np.unique(np.concatenate([d["ts"][N1 - 1:] for d in data.values()]))
    timeline = [int(t) for t in timeline]
    oos_ts = timeline[-1] - OOS_DAYS * 24 * H1
    days_total = (timeline[-1] - timeline[0]) / (24 * H1)
    print(f"\nTimeline: {days_total:.0f} days | symbols: {len(data)} | OOS = last {OOS_DAYS} days\n", flush=True)

    lines = [f"BACKTEST | {days_total:.0f}d | {len(data)} symbols | start ${INITIAL_BALANCE:.0f} | {LEVERAGE}x | "
             f"max {MAX_OPEN} pos | fee {FEE_RATE * 100:.2f}% | slip {SLIPPAGE * 100:.2f}%"]
    edge_lines = edge_study(data)
    print("\n".join(edge_lines), flush=True)
    lines.extend(edge_lines)
    for name, risk, side_only in SCENARIOS:
        r = simulate(data, timeline, risk, side_only)
        tr = r["trades"]
        is_tr = [x for x in tr if x["t_open"] < oos_ts]
        oos_tr = [x for x in tr if x["t_open"] >= oos_ts]
        ret = (r["balance"] / INITIAL_BALANCE - 1) * 100
        block = [
            f"\n{name}",
            f"  final ${r['balance']:.2f} ({ret:+.1f}%) | max DD (mark-to-market) {r['max_dd']:.1f}% | open at end: {r['open_left']}",
            fmt("ALL", stats(tr)),
            fmt("IN-SAMPLE", stats(is_tr)),
            fmt("OOS", stats(oos_tr)),
            side_line(tr),
        ]
        lines.extend(block)
        print("\n".join(block), flush=True)

    send_tg("\n".join(lines))


if __name__ == "__main__":
    main()
