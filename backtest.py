"""
backtest_v2.py - corrected backtest for the Fibo + Divergence (1h / 4h trend) strategy.

What is fixed compared to the old backtest.py:
  1. All symbols are simulated TOGETHER on one shared timeline and one shared balance
     (max open positions, 4h cooldown and margin cap behave exactly like bot.py).
  2. The 4h trend filter only uses CLOSED 4h candles (no look-ahead).
  3. The candle right after entry is checked for SL/TP (old code skipped it).
  4. Intrabar order is pessimistic: SL is checked before TP; breakeven stop after TP1
     only becomes active from the NEXT candle.
  5. Gap-aware stop fills + slippage on entry and stop exits.
  6. Exit types are counted separately (SL / stop after TP1 / TP2 / LIQ); "win" means net PnL > 0.
  7. Results are split into in-sample and out-of-sample (last OOS_DAYS days).
  8. Drawdown is measured on mark-to-market equity, not only on closed trades.
  9. Data errors are printed (no silent `except: break`), gaps are reported.

Run:    python backtest_v2.py
Smoke:  python backtest_v2.py --synthetic     (random data, only checks that the code runs)
"""
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

# ============================ CONFIG ============================
INITIAL_BALANCE = 100.0
LEVERAGE = 15              # must equal LEVERAGE in strategy.py (liq distance depends on it)
FEE_RATE = 0.0006
SLIPPAGE = 0.0003          # applied on entry fill and on stop-loss exits
RISK_PCT = 0.04
MAX_OPEN = 3
MARGIN_CAP = 0.45          # max share of free balance used as margin for one trade
COOLDOWN_MS = 4 * 3600 * 1000

DAYS = int(os.getenv("BT_DAYS", "180"))
OOS_DAYS = int(os.getenv("BT_OOS_DAYS", "30"))
WARMUP_1H = 215            # skip first candles of each symbol (indicator warm-up)
HTF_MIN = 250              # min closed 4h candles before the trend filter is trusted

H1 = 3600 * 1000
H4 = 4 * H1

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT",
]

# name, flexible divergence, 4h EMA column for trend
SCENARIOS = [
    ("A: base (strict, 4h EMA50)",          False, "ema50"),
    ("B: flexible divergence, EMA50",       True,  "ema50"),
    ("C: strict, 4h EMA200",                False, "ema200"),
    ("D: flexible divergence, EMA200",      True,  "ema200"),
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
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    # drop the candle that is still forming
    if len(df) and df["timestamp"].iloc[-1] + tf_ms > now:
        df = df.iloc[:-1].reset_index(drop=True)
    return df


def synthetic_df(tf_ms, n, seed, start_ts):
    rng = np.random.default_rng(seed)
    vol = 0.006 if tf_ms == H1 else 0.012
    ret = rng.normal(0, vol, n)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[100.0], close[:-1]])
    wick = np.abs(rng.normal(0, vol * 0.6, n))
    high = np.maximum(open_, close) * (1 + wick)
    low = np.minimum(open_, close) * (1 - wick)
    ts = start_ts + np.arange(n) * tf_ms
    return pd.DataFrame({"timestamp": ts, "open": open_, "high": high, "low": low,
                         "close": close, "volume": 1.0})


def add_indicators(df):
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["bull_ob"] = df["low"].rolling(40).min()
    df["bear_ob"] = df["high"].rolling(40).max()
    return df


def to_arrays(df):
    d = {c: df[c].to_numpy(dtype=float) for c in
         ["open", "high", "low", "close", "rsi", "macd", "ema50", "ema200", "bull_ob", "bear_ob"]}
    d["ts"] = df["timestamp"].to_numpy(dtype=np.int64)
    d["idx"] = {int(t): i for i, t in enumerate(d["ts"])}
    return d


def build_trend(d1, d4, col):
    """+1 = UP, -1 = DOWN, 0 = unknown. Uses only 4h candles that are CLOSED
    at the moment the 1h candle closes."""
    close_times = d4["ts"] + H4
    idx = np.searchsorted(close_times, d1["ts"] + H1, side="right") - 1
    ok = idx >= HTF_MIN
    safe = np.clip(idx, 0, None)
    c = d4["close"][safe]
    e = d4[col][safe]
    trend = np.zeros(len(d1["ts"]), dtype=int)
    trend[ok & (c > e)] = 1
    trend[ok & (c <= e)] = -1
    return trend


def load_data():
    ex = None
    if not SYNTHETIC:
        import ccxt
        ex = ccxt.xt({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    data = {}
    print(f"Fetching {DAYS}d of 1h and 4h data for {len(SYMBOLS)} symbols...", flush=True)
    for k, sym in enumerate(SYMBOLS):
        if SYNTHETIC:
            now = int(time.time() * 1000) // H4 * H4
            n1 = (DAYS + 12) * 24
            n4 = (DAYS + 70) * 6
            df1 = synthetic_df(H1, n1, k, now - n1 * H1)
            df4 = synthetic_df(H4, n4, 100 + k, now - n4 * H4)
        else:
            df1 = fetch_ohlcv_days(ex, sym, "1h", DAYS + 12)
            df4 = fetch_ohlcv_days(ex, sym, "4h", DAYS + 70)
        if len(df1) < WARMUP_1H + 50 or len(df4) < HTF_MIN + 10:
            print(f"  {sym}: not enough data (1h={len(df1)}, 4h={len(df4)}) -> skipped", flush=True)
            continue
        gaps1 = int((np.diff(df1["timestamp"].to_numpy()) != H1).sum())
        gaps4 = int((np.diff(df4["timestamp"].to_numpy()) != H4).sum())
        print(f"  {sym}: 1h={len(df1)} (gaps {gaps1}) | 4h={len(df4)} (gaps {gaps4})", flush=True)
        d1 = to_arrays(add_indicators(df1))
        d4 = to_arrays(add_indicators(df4))
        d1["trend_ema50"] = build_trend(d1, d4, "ema50")
        d1["trend_ema200"] = build_trend(d1, d4, "ema200")
        data[sym] = d1
    return data


# ============================ SIGNAL ============================
def signal_at(d, s, trend, flexible):
    """Same rules as check_1h_signal in the old backtest.
    s = index of the just-CLOSED 1h candle (the signal candle). Entry = its close."""
    n_win = 38 if flexible else 33
    lo_i = s - n_win
    if lo_i < 0:
        return None
    wh = d["high"][lo_i:s]
    wl = d["low"][lo_i:s]
    highest, lowest = wh.max(), wl.min()
    diff = highest - lowest
    if diff == 0 or (diff / lowest) < (0.018 if flexible else 0.020):
        return None

    liq_dist = (1 / LEVERAGE) * 0.90
    fib_level = 0.500 if flexible else 0.618
    div_tol = 0.990 if flexible else 0.996
    c_o, c_h, c_l, c_c = d["open"][s], d["high"][s], d["low"][s], d["close"][s]

    if trend == "DOWN":
        fib_zone = lowest + diff * fib_level
        in_zone = (c_h >= fib_zone) and (c_h >= d["bear_ob"][s] * 0.988)
        p = lo_i + int(np.argmax(wh))
        div = (c_h >= d["high"][p] * div_tol and d["rsi"][s] < d["rsi"][p]
               and d["macd"][s] < d["macd"][p] and c_c < c_o)
        if in_zone and div:
            entry = c_c
            sl_dist = max(0.010, min((highest * 1.003 - entry) / entry, 0.025))
            sl = entry * (1 + sl_dist)
            risk = sl - entry
            return {"side": "SHORT", "entry": entry, "sl": sl,
                    "tp1": entry - risk * 1.8, "tp2": entry - risk * 3.0,
                    "liq": entry * (1 + liq_dist)}

    if trend == "UP":
        fib_zone = highest - diff * fib_level
        in_zone = (c_l <= fib_zone) and (c_l <= d["bull_ob"][s] * 1.012)
        p = lo_i + int(np.argmin(wl))
        div = (c_l <= d["low"][p] * (2 - div_tol) and d["rsi"][s] > d["rsi"][p]
               and d["macd"][s] > d["macd"][p] and c_c > c_o)
        if in_zone and div:
            entry = c_c
            sl_dist = max(0.010, min((entry - lowest * 0.997) / entry, 0.025))
            sl = entry * (1 - sl_dist)
            risk = entry - sl
            return {"side": "LONG", "entry": entry, "sl": sl,
                    "tp1": entry + risk * 1.8, "tp2": entry + risk * 3.0,
                    "liq": entry * (1 - liq_dist)}
    return None


# ============================ SIMULATION ============================
def simulate(data, timeline, flexible, ema_col, risk_pct):
    balance = INITIAL_BALANCE
    open_pos, trades, last_open = [], [], {}
    peak, max_dd = balance, 0.0
    trend_key = "trend_" + ema_col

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

        # ---------- 2) look for new signals on the candle that just closed ----------
        free = balance - sum(p["margin"] for p in open_pos)
        if len(open_pos) < MAX_OPEN and free > 5.0:
            for sym in SYMBOLS:
                if len(open_pos) >= MAX_OPEN:
                    break
                d = data.get(sym)
                if d is None:
                    continue
                j = d["idx"].get(t)
                if j is None or j < WARMUP_1H:
                    continue
                if any(p["sym"] == sym for p in open_pos):
                    continue
                if t - last_open.get(sym, -10 ** 18) < COOLDOWN_MS:
                    continue
                tr = d[trend_key][j]
                if tr == 0:
                    continue
                sig = signal_at(d, j, "UP" if tr == 1 else "DOWN", flexible)
                if not sig:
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
    gross_win = nets[nets > 0].sum()
    gross_loss = -nets[nets < 0].sum()
    c = Counter(x["reason"] for x in trades)
    return {
        "n": n,
        "win": (nets > 0).mean() * 100,
        "avg_r": rs.mean(),
        "sum_r": rs.sum(),
        "pf": (gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        "sl": c["SL"], "be": c["STOP_AFTER_TP1"], "tp2": c["TP2"], "liq": c["LIQ"],
    }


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


def main():
    data = load_data()
    if not data:
        print("No data loaded.")
        return

    timeline = np.unique(np.concatenate([d["ts"][WARMUP_1H:] for d in data.values()]))
    timeline = [int(t) for t in timeline]
    oos_ts = timeline[-1] - OOS_DAYS * 24 * H1
    days_total = (timeline[-1] - timeline[0]) / (24 * H1)
    print(f"\nTimeline: {days_total:.0f} days, symbols: {len(data)}, "
          f"OOS = last {OOS_DAYS} days\n", flush=True)

    lines = [f"BACKTEST v2 | {days_total:.0f}d | {len(data)} symbols | start ${INITIAL_BALANCE:.0f} | "
             f"{LEVERAGE}x | risk {RISK_PCT*100:.0f}% | max {MAX_OPEN} pos | fee {FEE_RATE*100:.2f}% | slip {SLIPPAGE*100:.2f}%"]
    for name, flexible, ema_col in SCENARIOS:
        r = simulate(data, timeline, flexible, ema_col, RISK_PCT)
        tr = r["trades"]
        is_tr = [x for x in tr if x["t_open"] < oos_ts]
        oos_tr = [x for x in tr if x["t_open"] >= oos_ts]
        ret = (r["balance"] / INITIAL_BALANCE - 1) * 100
        block = [
            f"\n{name}",
            f"  final balance ${r['balance']:.2f} ({ret:+.1f}%) | max DD (mark-to-market) {r['max_dd']:.1f}% | open at end: {r['open_left']}",
            fmt("ALL", stats(tr)),
            fmt("IN-SAMPLE", stats(is_tr)),
            fmt("OOS", stats(oos_tr)),
            side_line(tr),
        ]
        lines.extend(block)
        print("\n".join(block), flush=True)

    report = "\n".join(lines)
    try:
        with open("backtest_v2_report.txt", "w") as f:
            f.write(report)
    except Exception:
        pass
    send_tg(report)


if __name__ == "__main__":
    main()
