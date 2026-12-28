""" backtest.py - Fast 180d comparison: BOS_RSI vs Donchian vs Supertrend vs Squeeze (Risk 0.5% & 1.5%). """
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd

from strategy import (
    LOOKBACK,
    calculate_rsi_ewm,
    calculate_atr,
    calculate_adx,
    calculate_risk_and_liquidation,
    _make_fib_levels,
)

# ============================ CONFIG ============================
INITIAL_BALANCE = 200.0
LEVERAGE = 20
FEE_RATE = 0.0006
SLIPPAGE = 0.0003
MAX_OPEN = 3
MAX_PER_SIDE = 2
MARGIN_CAP = 0.85
COOLDOWN_MS = 1 * 3600 * 1000   # 1 ساعت کول‌داون
MIN_SL_PCT = 0.004
RISK_LEVELS = [0.005, 0.015]    # مقایسه ریسک 0.50% و 1.50%
CACHE_DIR = ".ohlcv_cache"

DAYS = int(os.getenv("BT_DAYS", "180"))
OOS_DAYS = int(os.getenv("BT_OOS_DAYS", "30"))

N_LTF = 229
N_HTF = 69
M15 = 15 * 60 * 1000
H1 = 60 * 60 * 1000
COLS = ["timestamp", "open", "high", "low", "close", "volume"]

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT",
]

STRATEGIES = ["BOS_RSI", "DONCHIAN_20", "SUPERTREND", "SQUEEZE_MOM"]


# ============================ HELPERS ============================
def _build_sig(side, strategy_name, entry, swing_ext, highest_price, lowest_price):
    risk_data = calculate_risk_and_liquidation(entry, side, swing_ext, LEVERAGE)
    return {
        "side": side,
        "strategy": strategy_name,
        "entry": round(float(entry), 6),
        "fib_levels": _make_fib_levels(float(highest_price), float(lowest_price), side),
        **risk_data,
    }


def compute_supertrend_dir(h, l, c, atr, mult=3.0):
    n = len(c)
    hl2 = (h + l) / 2.0
    upper_basic = hl2 + mult * atr
    lower_basic = hl2 - mult * atr

    upper = np.copy(upper_basic)
    lower = np.copy(lower_basic)
    direction = np.ones(n, dtype=np.int8)  # 1 = UP, -1 = DOWN

    for i in range(1, n):
        if np.isnan(atr[i]) or np.isnan(atr[i - 1]):
            continue
        if upper_basic[i] < upper[i - 1] or c[i - 1] > upper[i - 1]:
            upper[i] = upper_basic[i]
        else:
            upper[i] = upper[i - 1]

        if lower_basic[i] > lower[i - 1] or c[i - 1] < lower[i - 1]:
            lower[i] = lower_basic[i]
        else:
            lower[i] = lower[i - 1]

        if direction[i - 1] == -1 and c[i] > upper[i]:
            direction[i] = 1
        elif direction[i - 1] == 1 and c[i] < lower[i]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

    return direction


def compute_all_signals(df_ltf, df_htf):
    close_htf = df_htf["close"].to_numpy(dtype=float)
    ts_htf_close = df_htf["timestamp"].to_numpy(dtype=float) + H1
    ema50_htf = pd.Series(close_htf).ewm(span=50, adjust=False).mean().to_numpy()

    ts_ltf = df_ltf["timestamp"].to_numpy(dtype=np.int64)
    c = df_ltf["close"].to_numpy(dtype=float)
    h = df_ltf["high"].to_numpy(dtype=float)
    l = df_ltf["low"].to_numpy(dtype=float)

    s_c = pd.Series(c)
    s_h = pd.Series(h)
    s_l = pd.Series(l)

    rsi = calculate_rsi_ewm(s_c, 14).to_numpy()
    atr = calculate_atr(df_ltf, 14).to_numpy()
    adx = calculate_adx(df_ltf, 14).to_numpy()

    # Donchian / Pivot
    swing_high_20 = s_h.shift(2).rolling(20).max().to_numpy()
    donch_high_20 = s_h.shift(1).rolling(20).max().to_numpy()
    swing_low_20 = s_l.shift(1).rolling(20).min().to_numpy()
    hi_win_arr = s_h.shift(1).rolling(LOOKBACK - 2).max().to_numpy()
    lo_win_arr = s_l.shift(1).rolling(LOOKBACK - 2).min().to_numpy()

    # Supertrend (14, 3.0)
    st_dir = compute_supertrend_dir(h, l, c, atr, mult=3.0)

    # Squeeze Momentum: BB(20, 2.0) inside KC(20, 1.5)
    bb_mid = s_c.rolling(20).mean().to_numpy()
    bb_std = s_c.rolling(20).std().to_numpy()
    bb_up = bb_mid + 2.0 * bb_std
    bb_low = bb_mid - 2.0 * bb_std
    kc_mid = s_c.ewm(span=20, adjust=False).mean().to_numpy()
    kc_up = kc_mid + 1.5 * atr
    kc_low = kc_mid - 1.5 * atr
    squeeze_on = (bb_low > kc_low) & (bb_up < kc_up)

    # نگاشت روند 1h به 15m (بدون look-ahead)
    m_htf = np.searchsorted(ts_htf_close, ts_ltf + M15, side="right")
    htf_up = np.zeros(len(df_ltf), dtype=bool)
    ok_h = m_htf >= 55
    last_h = np.clip(m_htf - 1, 0, None)
    htf_up[ok_h] = close_htf[last_h[ok_h]] > ema50_htf[last_h[ok_h]]

    out = {st: {} for st in STRATEGIES}
    n = len(df_ltf)
    for i in range(N_LTF - 1, n):
        if (
            not htf_up[i]
            or np.isnan(atr[i])
            or np.isnan(adx[i])
            or np.isnan(rsi[i])
            or atr[i] <= 0
        ):
            continue

        hi_win = hi_win_arr[i]
        lo_win = lo_win_arr[i]
        if np.isnan(hi_win) or np.isnan(lo_win) or (hi_win - lo_win) <= 0:
            continue

        ts_val = int(ts_ltf[i])

        # 1) BOS_RSI
        if adx[i] >= 23 and (not np.isnan(swing_high_20[i])) and c[i] > swing_high_20[i] and (50 < rsi[i] < 72):
            out["BOS_RSI"][ts_val] = _build_sig("LONG", "BOS_RSI", c[i], swing_high_20[i] - atr[i], hi_win, lo_win)

        # 2) DONCHIAN_20
        if adx[i] >= 20 and (not np.isnan(donch_high_20[i])) and c[i] > donch_high_20[i] and (not np.isnan(swing_low_20[i])):
            out["DONCHIAN_20"][ts_val] = _build_sig("LONG", "DONCHIAN_20", c[i], c[i] - 2.0 * atr[i], hi_win, lo_win)

        # 3) SUPERTREND
        if adx[i] >= 20 and st_dir[i] == 1 and st_dir[i - 1] == -1:
            out["SUPERTREND"][ts_val] = _build_sig("LONG", "SUPERTREND", c[i], c[i] - 2.0 * atr[i], hi_win, lo_win)

        # 4) SQUEEZE_MOM (خروج از فشردگی به سمت بالا)
        if squeeze_on[i - 1] and (not squeeze_on[i]) and c[i] > bb_mid[i] and rsi[i] > 52 and (not np.isnan(swing_low_20[i])):
            out["SQUEEZE_MOM"][ts_val] = _build_sig("LONG", "SQUEEZE_MOM", c[i], swing_low_20[i], hi_win, lo_win)

    return out


# ============================ DATA ============================
def _cache_path(symbol, tf, days):
    safe_sym = symbol.replace("/", "_").replace(":", "_")
    return os.path.join(CACHE_DIR, f"{safe_sym}_{tf}_{days}d.csv")


def fetch_ohlcv_days(ex, symbol, tf, days):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cpath = _cache_path(symbol, tf, days)
    if os.path.exists(cpath):
        try:
            df = pd.read_csv(cpath)
            if len(df) > 0:
                print(f"  [cache] loaded {symbol} {tf} ({len(df)} rows)", flush=True)
                return df
        except Exception:
            pass

    tf_ms = M15 if tf == "15m" else H1
    now = ex.milliseconds()
    since = now - days * 24 * H1
    rows, fails = [], 0
    while since < now:
        try:
            batch = ex.fetch_ohlcv(symbol, timeframe=tf, since=since, limit=1000)
            fails = 0
        except Exception:
            fails += 1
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
        time.sleep(0.08)

    df = pd.DataFrame(rows, columns=COLS)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    if len(df) and df["timestamp"].iloc[-1] + tf_ms > now:
        df = df.iloc[:-1].reset_index(drop=True)
    if len(df) > 0:
        df.to_csv(cpath, index=False)
    return df


def load_data():
    import ccxt
    ex = ccxt.xt({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    data = {}
    print(f"Loading {DAYS}d of 15m/1h data for {len(SYMBOLS)} symbols...", flush=True)
    t0 = time.time()
    for sym in SYMBOLS:
        df_ltf = fetch_ohlcv_days(ex, sym, "15m", DAYS + 3)
        df_htf = fetch_ohlcv_days(ex, sym, "1h", DAYS + 5)
        if len(df_ltf) < N_LTF + 50 or len(df_htf) < N_HTF + 10:
            continue
        sigs_map = compute_all_signals(df_ltf, df_htf)
        counts = " | ".join(f"{k}={len(v)}" for k, v in sigs_map.items())
        print(f"  {sym}: {counts}", flush=True)
        a_ltf = df_ltf[COLS].to_numpy(dtype=float)
        ts = a_ltf[:, 0].astype(np.int64)
        data[sym] = {
            "ts": ts,
            "open": a_ltf[:, 1],
            "high": a_ltf[:, 2],
            "low": a_ltf[:, 3],
            "close": a_ltf[:, 4],
            "idx": {int(t): i for i, t in enumerate(ts)},
            "sigs_map": sigs_map,
        }
    print(f"Data + all 4 strategies ready in {time.time() - t0:.1f}s", flush=True)
    return data


# ============================ SIMULATION ============================
def simulate(data, timeline, strategy_name, risk_pct):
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
            res = None
            if lo <= p["sl"]:
                px = min(p["sl"], o) * (1 - SLIPPAGE)
                res = (px, "LIQ" if px <= p["liq"] else ("STOP_AFTER_TP1" if p["tp1_hit"] else "SL"))
            else:
                if (not p["tp1_hit"]) and hi >= p["tp1"]:
                    half = p["margin"] * 0.5 * LEVERAGE
                    pnl_h = ((p["tp1"] - p["entry"]) / p["entry"]) * half - half * FEE_RATE
                    balance += pnl_h
                    p["realized"] += pnl_h
                    p["margin"] *= 0.5
                    p["sl"] = p["entry"]
                    p["tp1_hit"] = True
                if p["tp1_hit"] and hi >= p["tp2"]:
                    res = (p["tp2"], "TP2")
            if res is None:
                still.append(p)
                continue
            px, reason = res
            rn = p["margin"] * LEVERAGE
            pnl = -p["margin"] if reason == "LIQ" else (((px - p["entry"]) / p["entry"]) * rn - rn * FEE_RATE)
            balance += pnl
            net = p["realized"] + pnl - p["open_fee"]
            trades.append({
                "sym": p["sym"],
                "t_open": p["t_open"],
                "t_close": t,
                "reason": reason,
                "net": net,
                "r": net / p["risk_amt"],
            })

        open_pos = still
        free = balance - sum(p["margin"] for p in open_pos)
        if len(open_pos) < MAX_OPEN and free > 5.0:
            for sym in SYMBOLS:
                if len(open_pos) >= MAX_OPEN:
                    break
                d = data.get(sym)
                if d is None:
                    continue
                sig = d["sigs_map"][strategy_name].get(t)
                if not sig:
                    continue
                if any(p["sym"] == sym for p in open_pos):
                    continue
                if len(open_pos) >= MAX_PER_SIDE:
                    continue
                if t - last_open.get(sym, -10 ** 18) < COOLDOWN_MS:
                    continue
                fill = sig["entry"] * (1 + SLIPPAGE)
                sl_pct = abs(sig["sl"] - fill) / fill
                if sl_pct < MIN_SL_PCT:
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
                    "sym": sym,
                    "entry": fill,
                    "sl": sig["sl"],
                    "tp1": sig["tp1"],
                    "tp2": sig["tp2"],
                    "liq": sig["liq"],
                    "margin": margin,
                    "open_fee": fee,
                    "risk_amt": margin * LEVERAGE * sl_pct,
                    "tp1_hit": False,
                    "realized": 0.0,
                    "t_open": t,
                })
                last_open[sym] = t

        unreal = 0.0
        for p in open_pos:
            d = data[p["sym"]]
            j = d["idx"].get(t)
            if j is not None:
                c = d["close"][j]
                unreal += ((c - p["entry"]) / p["entry"]) * p["margin"] * LEVERAGE
        eq = balance + unreal
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak * 100)
        if balance <= 5.0:
            break

    return {"balance": balance, "trades": trades, "max_dd": max_dd, "open_left": len(open_pos)}


def stats(trades):
    n = len(trades)
    if n == 0:
        return None
    nets = np.array([x["net"] for x in trades])
    rs = np.array([x["r"] for x in trades])
    gw, gl = nets[nets > 0].sum(), -nets[nets < 0].sum()
    c = Counter(x["reason"] for x in trades)
    return {
        "n": n,
        "win": (nets > 0).mean() * 100,
        "avg_r": rs.mean(),
        "sum_r": rs.sum(),
        "pf": (gw / gl) if gl > 0 else float("inf"),
        "sl": c["SL"],
        "be": c["STOP_AFTER_TP1"],
        "tp2": c["TP2"],
        "liq": c["LIQ"],
    }


def fmt(label, s):
    if s is None:
        return f"  {label:<10} no trades"
    pf = "inf" if s["pf"] == float("inf") else f"{s['pf']:.2f}"
    return (
        f"  {label:<10} n={s['n']:<4} win={s['win']:.1f}% avgR={s['avg_r']:+.2f} sumR={s['sum_r']:+.1f} "
        f"PF={pf} | SL {s['sl']} / stop-after-TP1 {s['be']} / TP2 {s['tp2']} / LIQ {s['liq']}"
    )


def main():
    data = load_data()
    if not data:
        print("No data loaded.")
        return
    timeline = [int(t) for t in np.unique(np.concatenate([d["ts"][N_LTF - 1:] for d in data.values()]))]
    oos_ts = timeline[-1] - OOS_DAYS * 24 * H1
    days_total = (timeline[-1] - timeline[0]) / (24 * H1)
    print(f"\nTimeline: {days_total:.0f} days | symbols: {len(data)} | OOS = last {OOS_DAYS} days | BAL=${INITIAL_BALANCE:.0f} | LEV={LEVERAGE}x\n", flush=True)

    for risk_pct in RISK_LEVELS:
        print(f"================ RISK {risk_pct*100:.2f}% ================", flush=True)
        for st in STRATEGIES:
            r = simulate(data, timeline, st, risk_pct)
            tr = r["trades"]
            is_tr = [x for x in tr if x["t_open"] < oos_ts]
            oos_tr = [x for x in tr if x["t_open"] >= oos_ts]
            ret = (r["balance"] / INITIAL_BALANCE - 1) * 100
            monthly = ret / max(1.0, days_total / 30.0)
            print("\n".join([
                f"\n{st} (risk {risk_pct*100:.2f}% | MAX_OPEN={MAX_OPEN})",
                f"  final ${r['balance']:.2f} ({ret:+.1f}% | ~{monthly:+.1f}%/mo) | max DD {r['max_dd']:.1f}% | open: {r['open_left']}",
                fmt("ALL", stats(tr)),
                fmt("IN-SAMPLE", stats(is_tr)),
                fmt("OOS", stats(oos_tr)),
            ]), flush=True)


if __name__ == "__main__":
    main()
