""" backtest.py - 15m Entry + 1h Trend Filter Backtest. """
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
MAX_OPEN = 3                  # کاهش از 6 به 3 برای مهار دراودان
MAX_PER_SIDE = 2              # کاهش از 3 به 2 برای کنترل همبستگی
MARGIN_CAP = 0.85
COOLDOWN_MS = 1 * 3600 * 1000   # 1 ساعت کول‌داون (4 کندل 15 دقیقه‌ای)
MIN_SL_PCT = 0.004            # مقدار پیش‌فرض حداقل فاصله استاپ‌لاس
CACHE_DIR = ".ohlcv_cache"

DAYS = int(os.getenv("BT_DAYS", "180"))      # 180 روز = حدود 17,280 کندل 15m برای هر ارز
OOS_DAYS = int(os.getenv("BT_OOS_DAYS", "30"))

N_LTF = 229   # 15m candles
N_HTF = 69    # 1h candles
M15 = 15 * 60 * 1000
H1 = 60 * 60 * 1000
COLS = ["timestamp", "open", "high", "low", "close", "volume"]

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT",
]

SCENARIOS = [
    ("LONG 0.50% | MIN_SL 0.4%", 0.0050, "LONG", 0.004),
    ("LONG 0.50% | MIN_SL 0.6%", 0.0050, "LONG", 0.006),
    ("LONG 0.50% | MIN_SL 0.8%", 0.0050, "LONG", 0.008),
    ("LONG 0.50% | MIN_SL 1.0%", 0.0050, "LONG", 0.010),
]

SYNTHETIC = "--synthetic" in sys.argv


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
        time.sleep(0.08)

    df = pd.DataFrame(rows, columns=COLS)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    if len(df) and df["timestamp"].iloc[-1] + tf_ms > now:
        df = df.iloc[:-1].reset_index(drop=True)

    if len(df) > 0:
        df.to_csv(cpath, index=False)
    return df


def synthetic_df(tf_ms, n, seed, start_ts):
    rng = np.random.default_rng(seed)
    vol = 0.003 if tf_ms == M15 else 0.006
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    wick = np.abs(rng.normal(0, vol * 0.6, n))
    return pd.DataFrame({
        "timestamp": start_ts + np.arange(n) * tf_ms,
        "open": open_,
        "high": np.maximum(open_, close) * (1 + wick),
        "low": np.minimum(open_, close) * (1 - wick),
        "close": close,
        "volume": 1.0,
    })


def make_df(a, lo, hi, step):
    block = a[lo:hi]
    last = block[-1]
    c = last[4]
    dummy = np.array([[last[0] + step, c, c, c, c, 0.0]])
    return pd.DataFrame(np.vstack([block, dummy]), columns=COLS)


def trend_array(a_ltf, a_htf):
    close_htf = a_htf[:, 4]
    ema = pd.Series(close_htf).ewm(span=50, adjust=False).mean().to_numpy()
    m = np.searchsorted(a_htf[:, 0] + H1, a_ltf[:, 0] + M15, side="right")
    last = np.clip(m - 1, 0, None)
    tr = np.zeros(len(a_ltf), dtype=int)
    ok = m >= 60
    tr[ok & (close_htf[last] > ema[last])] = 1
    tr[ok & (close_htf[last] <= ema[last])] = -1
    return tr


def compute_signals(a_ltf, a_htf):
    close_times_htf = a_htf[:, 0] + H1
    sigs = {}
    for s in range(N_LTF - 1, len(a_ltf)):
        T = a_ltf[s, 0] + M15
        m = int(np.searchsorted(close_times_htf, T, side="right"))
        if m < N_HTF:
            continue
        df_ltf = make_df(a_ltf, s + 1 - N_LTF, s + 1, M15)
        df_htf = make_df(a_htf, m - N_HTF, m, H1)
        sig = analyze_fibo_strategy(df_ltf, df_htf)
        if sig:
            sigs[int(a_ltf[s, 0])] = sig
    return sigs


def load_data():
    ex = None
    if not SYNTHETIC:
        import ccxt
        ex = ccxt.xt({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    data = {}
    print(f"Fetching {DAYS}d of 15m/1h data for {len(SYMBOLS)} symbols...", flush=True)
    t0 = time.time()
    for k, sym in enumerate(SYMBOLS):
        if SYNTHETIC:
            now = int(time.time() * 1000) // H1 * H1
            n_ltf, n_htf = (DAYS + 3) * 96, (DAYS + 5) * 24
            df_ltf = synthetic_df(M15, n_ltf, k, now - n_ltf * M15)
            df_htf = synthetic_df(H1, n_htf, 100 + k, now - n_htf * H1)
        else:
            df_ltf = fetch_ohlcv_days(ex, sym, "15m", DAYS + 3)
            df_htf = fetch_ohlcv_days(ex, sym, "1h", DAYS + 5)
        if len(df_ltf) < N_LTF + 50 or len(df_htf) < N_HTF + 10:
            continue
        a_ltf = df_ltf[COLS].to_numpy(dtype=float)
        a_htf = df_htf[COLS].to_numpy(dtype=float)
        sigs = compute_signals(a_ltf, a_htf)
        nl = sum(1 for x in sigs.values() if x["side"] == "LONG")
        print(f"  {sym}: 15m={len(df_ltf)} | 1h={len(df_htf)} | signals: {nl} LONG / {len(sigs) - nl} SHORT", flush=True)
        ts = a_ltf[:, 0].astype(np.int64)
        data[sym] = {
            "ts": ts,
            "open": a_ltf[:, 1],
            "high": a_ltf[:, 2],
            "low": a_ltf[:, 3],
            "close": a_ltf[:, 4],
            "idx": {int(t): i for i, t in enumerate(ts)},
            "sigs": sigs,
            "trend": trend_array(a_ltf, a_htf),
        }
    print(f"Data + signals ready in {time.time() - t0:.0f}s", flush=True)
    return data


# ============================ SIMULATION ============================
def simulate(data, timeline, risk_pct, side_only, min_sl_pct=MIN_SL_PCT):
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
            trades.append({
                "sym": p["sym"],
                "side": p["side"],
                "strategy": p["strategy"],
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
                if sl_pct < min_sl_pct:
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
                    "side": sig["side"],
                    "strategy": sig.get("strategy", "UNKNOWN"),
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


def side_line(trades):
    out = []
    for side in ("LONG", "SHORT"):
        sub = [x for x in trades if x["side"] == side]
        out.append(f"{side}: n={len(sub)} sumR={sum(x['r'] for x in sub):+.1f}")
    return "  " + " | ".join(out)


def strategy_line(trades):
    out = []
    for st in sorted({x["strategy"] for x in trades}):
        sub = [x for x in trades if x["strategy"] == st]
        win = (np.array([x["net"] for x in sub]) > 0).mean() * 100
        out.append(f"{st}: n={len(sub)} win={win:.1f}% sumR={sum(x['r'] for x in sub):+.1f}")
    return "  " + " | ".join(out) if out else "  no strategy data"


def bracket_R(d, s, side, sl_pct, horizon=480):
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
    mtm = sgn * (c[end - 1] - e) / (e * sl_pct)
    return (0.9 + 0.5 * mtm if tp1_hit else mtm), tp1_hit


def measure(d, s, side, sl_pct):
    r = bracket_R(d, s, side, sl_pct)
    if r is None:
        return None
    g, tp1 = r
    sgn = 1 if side == "LONG" else -1
    e = d["close"][s]
    out = {"side": side, "g": g, "net": g - 2 * FEE_RATE / sl_pct, "tp1": 1.0 if tp1 else 0.0}
    for h in (16, 32):
        out[f"f{h}"] = sgn * (d["close"][s + h] - e) / (e * sl_pct) if s + h < len(d["close"]) else np.nan
    return out


def edge_study(data, K=15, seed=0):
    rng = np.random.default_rng(seed)
    rows = {"SIGNAL": [], "BASELINE": []}
    for sym, d in data.items():
        n = len(d["close"])
        pools = {}
        for t in (1, -1):
            idx = np.where(d["trend"] == t)[0]
            pools[t] = idx[(idx >= N_LTF - 1) & (idx < n - 2)]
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

    out = ["\nEDGE STUDY 15m/1h (R = stop distance; net = after 0.06% fees)"]
    for side in (None, "LONG", "SHORT"):
        label = side or "ALL"
        out.append(f"  [{label}]")
        res = {}
        for name in ("SIGNAL", "BASELINE"):
            lst = [x for x in rows[name] if side is None or x["side"] == side]
            res[name] = {k: agg(lst, k) for k in ("g", "net", "tp1", "f16", "f32")}
            g, net, tp1 = res[name]["g"], res[name]["net"], res[name]["tp1"]
            out.append(
                f"    {name:<9} n={len(lst):<5} gross {g[0]:+.3f}R (±{g[1]:.3f}) | net {net[0]:+.3f}R | "
                f"TP1 hit {tp1[0] * 100:.1f}%"
            )
        dg = res["SIGNAL"]["g"][0] - res["BASELINE"]["g"][0]
        se = np.sqrt(res["SIGNAL"]["g"][1] ** 2 + res["BASELINE"]["g"][1] ** 2)
        out.append(f"    signal minus baseline (gross): {dg:+.3f}R  (~{dg / se if se > 0 else float('nan'):+.1f} std errors)")
    return out


def main():
    data = load_data()
    if not data:
        print("No data loaded.")
        return
    timeline = np.unique(np.concatenate([d["ts"][N_LTF - 1:] for d in data.values()]))
    timeline = [int(t) for t in timeline]
    oos_ts = timeline[-1] - OOS_DAYS * 24 * H1
    days_total = (timeline[-1] - timeline[0]) / (24 * H1)
    print(f"\nTimeline: {days_total:.0f} days | symbols: {len(data)} | OOS = last {OOS_DAYS} days\n", flush=True)
    print("\n".join(edge_study(data)), flush=True)

    for name, risk, side_only, min_sl in SCENARIOS:
        r = simulate(data, timeline, risk, side_only, min_sl)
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
            strategy_line(tr),
        ]
        print("\n".join(block), flush=True)


if __name__ == "__main__":
    main()
