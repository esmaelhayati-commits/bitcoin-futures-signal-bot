"""
backtest.py - Testing Exit Optimization & Correlation Cap (Max 3 per side).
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
SLIPPAGE = 0.0003
MAX_OPEN = 6               # حداکثر 6 پوزیشن کل (حداکثر 3 لانگ + 3 شورت)
MAX_PER_SIDE = 3           # جلوگیری از لیکوئید/دراودان سنگین در یک کندل همبسته
MARGIN_CAP = 0.85
COOLDOWN_MS = 4 * 3600 * 1000

DAYS = int(os.getenv("BT_DAYS", "365"))
OOS_DAYS = int(os.getenv("BT_OOS_DAYS", "30"))

N1 = 229
N4 = 69

H1 = 3600 * 1000
H4 = 4 * H1
COLS = ["timestamp", "open", "high", "low", "close", "volume"]

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT",
]

# (name, risk_pct, side_only, single_tp_R) -> single_tp_R=None uses original TP1/TP2
SCENARIOS = [
    ("BOTH - Split TP (risk 2%)",          0.020, None,    None),
    ("BOTH - Single TP 2.0R (risk 2%)",    0.020, None,    2.0),
    ("BOTH - Single TP 2.5R (risk 2%)",    0.020, None,    2.5),
    ("SHORT - Single TP 2.5R (risk 2.5%)", 0.025, "SHORT", 2.5),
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
    if len(df) and df["timestamp"].iloc[-1] + tf_ms > now:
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
    block = a[lo:hi]
    last = block[-1]
    c = last[4]
    dummy = np.array([[last[0] + step, c, c, c, c, 0.0]])
    return pd.DataFrame(np.vstack([block, dummy]), columns=COLS)


def compute_signals(a1, a4):
    close_times4 = a4[:, 0] + H4
    sigs = {}
    for s in range(N1 - 1, len(a1)):
        T = a1[s, 0] + H1
        m = int(np.searchsorted(close_times4, T, side="right"))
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
            continue
        a1 = df1[COLS].to_numpy(dtype=float)
        a4 = df4[COLS].to_numpy(dtype=float)
        sigs = compute_signals(a1, a4)
        nl = sum(1 for x in sigs.values() if x["side"] == "LONG")
        print(f"  {sym}: signals: {nl} LONG / {len(sigs) - nl} SHORT", flush=True)
        ts = a1[:, 0].astype(np.int64)
        data[sym] = {"ts": ts, "open": a1[:, 1], "high": a1[:, 2], "low": a1[:, 3], "close": a1[:, 4],
                     "idx": {int(t): i for i, t in enumerate(ts)}, "sigs": sigs}
    print(f"Data + signals ready in {time.time() - t0:.0f}s", flush=True)
    return data


# ============================ SIMULATION ============================
def simulate(data, timeline, risk_pct, side_only, single_tp_r):
    balance = INITIAL_BALANCE
    open_pos, trades, last_open = [], [], {}
    peak, max_dd = balance, 0.0

    for t in timeline:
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
                if single_tp_r is not None:
                    hit_tp = (hi >= p["tp2"]) if is_long else (lo <= p["tp2"])
                    if hit_tp:
                        res = (p["tp2"], "TP2")
                else:
                    hit_tp1 = (hi >= p["tp1"]) if is_long else (lo <= p["tp1"])
                    if (not p["tp1_hit"]) and hit_tp1:
                        half = p["margin"] * 0.5 * LEVERAGE
                        gain = ((p["tp1"] - p["entry"]) / p["entry"]) if is_long else ((p["entry"] - p["tp1"]) / p["entry"])
                        pnl_h = gain * half - half * FEE_RATE
                        balance += pnl_h
                        p["realized"] += pnl_h
                        p["margin"] *= 0.5
                        p["sl"] = p["entry"]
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
                if sum(1 for p in open_pos if p["side"] == sig["side"]) >= MAX_PER_SIDE:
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

                risk_dist = abs(fill - sig["sl"])
                if single_tp_r is not None:
                    tp2 = (fill + risk_dist * single_tp_r) if is_long else (fill - risk_dist * single_tp_r)
                else:
                    tp2 = sig["tp2"]

                balance = round(balance - fee, 4)
                open_pos.append({
                    "sym": sym, "side": sig["side"], "entry": fill, "sl": sig["sl"],
                    "tp1": sig["tp1"], "tp2": tp2, "liq": sig["liq"],
                    "margin": margin, "open_fee": fee, "risk_amt": margin * LEVERAGE * sl_pct,
                    "tp1_hit": False, "realized": 0.0, "t_open": t,
                })
                last_open[sym] = t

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

    for name, risk, side_only, single_tp_r in SCENARIOS:
        r = simulate(data, timeline, risk, side_only, single_tp_r)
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
        print("\n".join(block), flush=True)


if __name__ == "__main__":
    main()
