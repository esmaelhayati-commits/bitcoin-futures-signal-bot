"""
backtest.py - بک‌تست استراتژی ICT (strategy.py نسخه 6.4)

قواعد واقع‌گرایانه:
  * سیگنال روی «بسته شدن» کندل i تولید می‌شود (فقط داده تا همان لحظه دیده می‌شود).
  * ورود روی «open کندل بعدی» (i+1) است، نه close کندل سیگنال.
  * سطح استاپ و تارگت همان سطوحی است که استراتژی داده؛ اگر open کندل بعدی از قبل
    فراتر از استاپ یا تارگت باشد، معامله رد می‌شود (SKIP_GAP).
  * اگر استاپ و تارگت در یک کندل با هم لمس شوند، فرض بدبینانه: استاپ اول خورده.
  * اگر open کندل از استاپ رد شده باشد (گپ)، خروج روی open (ضرر بیشتر از 1R).
  * کارمزد + slippage یک بار و صریح از هر معامله کسر می‌شود.
  * در هر لحظه فقط یک پوزیشن باز برای هر ارز.
  * حالت پیش‌فرض: SignalGuard مثل لایو (کول‌داون + zone_id).

نتیجه هر معامله بر حسب R (بعد از کارمزد) گزارش می‌شود، و فایل trades.csv ساخته می‌شود.
"""
import argparse
import logging
import math
import os
import sys
import time

import numpy as np
import pandas as pd

import strategy as st  # همان strategy.py (نسخه 6.4)

logging.getLogger("ict_strategy").setLevel(logging.CRITICAL)

DEFAULT_SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT", "LTC/USDT:USDT",
]

TF_MIN = {"15m": 15, "1h": 60}
WINDOW_15M = 300
WINDOW_1H = 200
WARMUP_DAYS = 12  # داده اضافه قبل از شروع بازه برای گرم شدن اندیکاتورها


# ----------------------------------------------------------------------------
# دریافت داده
# ----------------------------------------------------------------------------
def _cache_path(cache_dir: str, symbol: str, tf: str) -> str:
    name = symbol.replace("/", "_").replace(":", "_")
    return os.path.join(cache_dir, f"{name}_{tf}.csv")


def fetch_all(ex, symbol: str, tf: str, since_ms: int, end_ms: int, limit: int = 1000) -> pd.DataFrame:
    tf_ms = TF_MIN[tf] * 60_000
    rows = []
    cur = since_ms
    while cur < end_ms:
        batch = ex.fetch_ohlcv(symbol, tf, since=cur, limit=limit)
        if not batch:
            break
        rows.extend(batch)
        nxt = batch[-1][0] + tf_ms
        if nxt <= cur:
            break
        cur = nxt
        time.sleep(max(getattr(ex, "rateLimit", 200), 50) / 1000.0)

    if not rows:
        raise RuntimeError(f"no data for {symbol} {tf}")

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)

    # کندل ناقص آخر را حذف کن
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["timestamp"] + pd.Timedelta(minutes=TF_MIN[tf]) <= now].reset_index(drop=True)

    first_gap = (df["timestamp"].iloc[0] - pd.to_datetime(since_ms, unit="ms", utc=True)).total_seconds() / 86400
    if first_gap > 3:
        print(f"  [هشدار] {symbol} {tf}: داده از {df['timestamp'].iloc[0]} شروع می‌شود "
              f"(حدود {first_gap:.1f} روز دیرتر از درخواست)")
    return df


def load_data(args, symbols):
    os.makedirs(args.cache_dir, exist_ok=True)
    data = {}
    ex = None
    if not args.offline:
        import ccxt
        ex = getattr(ccxt, args.exchange)({"enableRateLimit": True, "options": {"defaultType": "swap"}})

    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days=args.days + WARMUP_DAYS)
    for sym in symbols:
        frames = {}
        for tf in ("15m", "1h"):
            path = _cache_path(args.cache_dir, sym, tf)
            if args.offline:
                if not os.path.exists(path):
                    print(f"  [رد شد] فایل کش {path} پیدا نشد")
                    frames = None
                    break
                df = pd.read_csv(path)
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            else:
                try:
                    df = fetch_all(ex, sym, tf, int(start.timestamp() * 1000), int(end.timestamp() * 1000))
                except Exception as exc:
                    print(f"  [رد شد] {sym} {tf}: {exc}")
                    frames = None
                    break
                df.to_csv(path, index=False)
            frames[tf] = df
        if frames:
            data[sym] = frames
            print(f"{sym:<16} | 15m: {len(frames['15m'])} کندل | 1h: {len(frames['1h'])} کندل")
    return data


# ----------------------------------------------------------------------------
# شبیه‌سازی خروج
# ----------------------------------------------------------------------------
def simulate_exit(side, start_idx, stop, target, o, h, l, c, max_bars):
    """از کندل start_idx (کندل ورود) شروع می‌کند. برمی‌گرداند: (idx, قیمت خروج, دلیل)."""
    last = len(o) - 1
    end = min(last, start_idx + max_bars - 1)
    for j in range(start_idx, end + 1):
        if side == "LONG":
            if o[j] <= stop:
                return j, float(o[j]), "SL_GAP"
            if l[j] <= stop:
                return j, float(stop), "SL"
            if h[j] >= target:
                return j, float(target), "TP"
        else:
            if o[j] >= stop:
                return j, float(o[j]), "SL_GAP"
            if h[j] >= stop:
                return j, float(stop), "SL"
            if l[j] <= target:
                return j, float(target), "TP"
    reason = "DATA_END" if end == last and (end - start_idx + 1) < max_bars else "TIMEOUT"
    return end, float(c[end]), reason


def trade_r(side, entry, stop, exit_price, cost_pct):
    sign = 1.0 if side == "LONG" else -1.0
    gross = sign * (exit_price - entry) / entry
    net = gross - cost_pct
    risk_pct = abs(entry - stop) / entry
    return net / (risk_pct + cost_pct)


# ----------------------------------------------------------------------------
# بک‌تست یک ارز
# ----------------------------------------------------------------------------
def run_symbol(symbol, d15, d1h, start_ts, max_bars, use_guard=True, cooldown=90):
    d15 = d15.reset_index(drop=True)
    d1h = d1h.reset_index(drop=True)

    o = d15["open"].values
    h = d15["high"].values
    l = d15["low"].values
    c = d15["close"].values

    ts15 = list(d15["timestamp"])
    close1h_ns = (d1h["timestamp"] + pd.Timedelta(minutes=60)).values.astype("datetime64[ns]").astype("int64")

    guard = st.SignalGuard(cooldown_minutes=cooldown, path=None) if use_guard else None

    trades = []
    skipped_gap = 0
    n_signals = 0
    n = len(d15)
    i0 = max(st.MIN_CANDLES, int(np.searchsorted(d15["timestamp"].values.astype("datetime64[ns]").astype("int64"),
                                                 start_ts.value, side="left")))
    in_pos_until = -1

    for i in range(i0, n - 1):
        if i < in_pos_until:
            continue

        now = ts15[i] + pd.Timedelta(minutes=15)
        k = int(np.searchsorted(close1h_ns, now.value, side="right"))
        if k < 60:
            continue

        w15 = d15.iloc[max(0, i - WINDOW_15M + 1): i + 1]
        w1 = d1h.iloc[max(0, k - WINDOW_1H): k]

        res = st.analyze_market(w15, w1, None, symbol, now=now, only_closed=True, max_stale_candles=None)
        if res.get("signal") not in ("LONG", "SHORT"):
            continue
        n_signals += 1

        if guard is not None:
            if not guard.check(res):
                continue
            guard.commit(res)

        side = res["side"]
        stop = float(res["stop"])
        target = float(res["target"])
        entry_idx = i + 1
        entry = float(o[entry_idx])

        invalid = (entry <= stop or entry >= target) if side == "LONG" else (entry >= stop or entry <= target)
        if invalid:
            skipped_gap += 1
            continue

        exit_idx, exit_price, reason = simulate_exit(side, entry_idx, stop, target, o, h, l, c, max_bars)
        r = trade_r(side, entry, stop, exit_price, st.ROUND_TRIP_COST_PCT)

        trades.append({
            "symbol": symbol,
            "side": side,
            "signal_time": ts15[i],
            "entry_time": ts15[entry_idx],
            "entry": entry,
            "stop": stop,
            "target": target,
            "exit_time": ts15[exit_idx] + pd.Timedelta(minutes=15),
            "exit": exit_price,
            "reason": reason,
            "bars": exit_idx - entry_idx + 1,
            "R": r,
        })
        in_pos_until = exit_idx

    return trades, n_signals, skipped_gap


# ----------------------------------------------------------------------------
# گزارش
# ----------------------------------------------------------------------------
def wilson(wins, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(trades, start_equity, risk_frac, skipped_gap, n_signals):
    print("=" * 56)
    print("📊 نتیجه بک‌تست ICT + Fibo OTE + Volume (نسخه %s)" % st.STRATEGY_VERSION)
    print("=" * 56)
    if not trades:
        print("هیچ معامله‌ای ثبت نشد.")
        return

    df = pd.DataFrame(trades).sort_values("exit_time").reset_index(drop=True)
    n = len(df)
    wins = int((df["R"] > 0).sum())
    losses = n - wins
    gross_win = df.loc[df["R"] > 0, "R"].sum()
    gross_loss = -df.loc[df["R"] <= 0, "R"].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else float("inf")
    exp_r = df["R"].mean()
    lo, hi = wilson(wins, n)

    # منحنی سرمایه با ریسک ثابت نسبت به سرمایه اولیه (بدون سود مرکب)
    cum_r = df["R"].cumsum()
    equity = start_equity * (1 + risk_frac * cum_r)
    peak = equity.cummax()
    max_dd_pct = float(((peak - equity) / peak).max() * 100)

    # بیشترین باخت متوالی
    streak = best = 0
    for r in df["R"]:
        streak = streak + 1 if r <= 0 else 0
        best = max(best, streak)

    print(f"سیگنال خام: {n_signals} | رد شده (گپ): {skipped_gap} | معاملات ثبت‌شده: {n}")
    print(f"برد: {wins} | باخت: {losses} | وین‌ریت: {wins / n * 100:.1f}% "
          f"(بازه اطمینان ۹۵٪: {lo * 100:.0f}% تا {hi * 100:.0f}%)")
    print(f"فاکتور سود (PF، بر حسب R): {pf:.2f}")
    print(f"امید ریاضی هر معامله: {exp_r:+.3f} R")
    print(f"میانگین برد: {df.loc[df['R'] > 0, 'R'].mean() if wins else 0:+.2f} R | "
          f"میانگین باخت: {df.loc[df['R'] <= 0, 'R'].mean() if losses else 0:+.2f} R")
    print(f"مجموع: {cum_r.iloc[-1]:+.2f} R")
    print(f"ریسک هر معامله: {risk_frac * 100:.1f}% از سرمایه اولیه (بدون سود مرکب)")
    print(f"موجودی اولیه: {start_equity:.2f} | نهایی: {equity.iloc[-1]:.2f} "
          f"({(equity.iloc[-1] / start_equity - 1) * 100:+.2f}%)")
    print(f"حداکثر افت سرمایه (Max DD): {max_dd_pct:.2f}%")
    print(f"بیشترین باخت متوالی: {best}")
    print(f"میانگین مدت نگهداری: {df['bars'].mean():.1f} کندل ۱۵دقیقه‌ای")

    print("\n--- دلیل خروج ---")
    g = df.groupby("reason")["R"].agg(["count", "mean", "sum"])
    for reason, row in g.iterrows():
        print(f"{reason:<9} | تعداد: {int(row['count']):>3} | میانگین R: {row['mean']:+.2f} | مجموع R: {row['sum']:+.2f}")

    print("\n--- به تفکیک ارز ---")
    g = df.groupby("symbol")["R"].agg(["count", "sum"])
    for sym, row in g.iterrows():
        w = int((df.loc[df["symbol"] == sym, "R"] > 0).sum())
        print(f"{sym:<16} | معاملات: {int(row['count']):>3} | برد: {w:>2} | مجموع R: {row['sum']:+.2f}")

    print("\n--- به تفکیک ماه (زمان ورود) ---")
    df["month"] = pd.to_datetime(df["entry_time"]).dt.strftime("%Y-%m")
    g = df.groupby("month")["R"].agg(["count", "sum"])
    for m, row in g.iterrows():
        print(f"{m} | معاملات: {int(row['count']):>3} | مجموع R: {row['sum']:+.2f}")

    print("\n--- به تفکیک جهت ---")
    g = df.groupby("side")["R"].agg(["count", "sum", "mean"])
    for sd, row in g.iterrows():
        print(f"{sd:<5} | معاملات: {int(row['count']):>3} | مجموع R: {row['sum']:+.2f} | میانگین: {row['mean']:+.2f}")

    print("=" * 56)
    if n < 100:
        print("⚠️ تعداد معاملات کمتر از ۱۰۰ است؛ نتیجه از نظر آماری قابل اتکا نیست.")


# ----------------------------------------------------------------------------
# تحلیل معاملات (MFE، RRهای مختلف، مدت تا استاپ، مقایسه با ورود تصادفی)
# ----------------------------------------------------------------------------
def _prepare_arrays(frames):
    d15 = frames["15m"].sort_values("timestamp").reset_index(drop=True)
    d1h = frames["1h"].sort_values("timestamp").reset_index(drop=True)
    ts_ns = d15["timestamp"].values.astype("datetime64[ns]").astype("int64")
    close1h_ns = (d1h["timestamp"] + pd.Timedelta(minutes=60)).values.astype("datetime64[ns]").astype("int64")
    c1 = d1h["close"]
    e20 = c1.ewm(span=20, adjust=False).mean()
    e50 = c1.ewm(span=50, adjust=False).mean()
    bias_long = ((c1 > e20) & (e20 > e50) & (e20 > e20.shift(2))).fillna(False).values
    bias_short = ((c1 < e20) & (e20 < e50) & (e20 < e20.shift(2))).fillna(False).values
    kmap = np.searchsorted(close1h_ns, ts_ns, side="right") - 1
    return {
        "o": d15["open"].values, "h": d15["high"].values, "l": d15["low"].values, "c": d15["close"].values,
        "ts_ns": ts_ns, "kmap": kmap, "bias_long": bias_long, "bias_short": bias_short,
    }


def _pf(r):
    r = np.asarray(r, dtype=float)
    gw = r[r > 0].sum()
    gl = -r[r <= 0].sum()
    return gw / gl if gl > 0 else float("inf")


def analyze_trades(trades, data, max_bars, samples=100, seed=42):
    cost = st.ROUND_TRIP_COST_PCT
    rng = np.random.default_rng(seed)
    tr = pd.DataFrame(trades).sort_values("entry_time").reset_index(drop=True)
    arr = {sym: _prepare_arrays(f) for sym, f in data.items()}

    rows = []
    for _, t in tr.iterrows():
        d = arr[t["symbol"]]
        i_entry = int(np.searchsorted(d["ts_ns"], t["entry_time"].value, side="left"))
        side, entry, stop = t["side"], float(t["entry"]), float(t["stop"])
        risk = abs(entry - stop)
        exit_idx = i_entry + int(t["bars"]) - 1
        # برای استاپ‌خورده‌ها کندل خروج حذف می‌شود (ترتیب high/low داخل کندل معلوم نیست)
        last = exit_idx - 1 if t["reason"] in ("SL", "SL_GAP") else exit_idx
        if last >= i_entry:
            if side == "LONG":
                mfe = (d["h"][i_entry:last + 1].max() - entry) / risk
            else:
                mfe = (entry - d["l"][i_entry:last + 1].min()) / risk
            mfe = max(float(mfe), 0.0)
        else:
            mfe = 0.0
        rows.append({"i_entry": i_entry, "risk_pct": risk / entry, "mfe": mfe})
    tr = pd.concat([tr, pd.DataFrame(rows)], axis=1)
    n = len(tr)

    print()
    print("=" * 56)
    print(f"🔍 تحلیل {n} معامله")
    print("=" * 56)

    # ۱) MFE
    print("\n--- ۱) بیشترین حرکت به نفع معامله قبل از خروج (MFE، بر حسب R) ---")
    print("(کران پایین: برای استاپ‌خورده‌ها کندل خروج حساب نشده)")
    sl = tr[tr["reason"].isin(["SL", "SL_GAP"])]
    for thr in (0.25, 0.5, 1.0, 1.5, 2.0):
        a = (tr["mfe"] >= thr).mean() * 100
        b = (sl["mfe"] >= thr).mean() * 100 if len(sl) else 0
        print(f"رسیدن به +{thr:.2f}R | همه معاملات: {a:5.1f}% | فقط استاپ‌خورده‌ها: {b:5.1f}%")
    if len(sl):
        print(f"میانه MFE استاپ‌خورده‌ها: {sl['mfe'].median():.2f} R")

    # ۲) RRهای دیگر
    print("\n--- ۲) همان ورودی و استاپ، با تارگت‌های مختلف (بعد از کارمزد) ---")
    print("RR تارگت | وین‌ریت | PF   | میانگین R | مجموع R")
    for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        rs = []
        for _, t in tr.iterrows():
            d = arr[t["symbol"]]
            side, entry, stop = t["side"], float(t["entry"]), float(t["stop"])
            risk = abs(entry - stop)
            target = entry + T * risk if side == "LONG" else entry - T * risk
            _, px, _ = simulate_exit(side, int(t["i_entry"]), stop, target, d["o"], d["h"], d["l"], d["c"], max_bars)
            rs.append(trade_r(side, entry, stop, px, cost))
        rs = np.array(rs)
        print(f"{T:>7.2f}R | {np.mean(rs > 0) * 100:6.1f}% | {_pf(rs):4.2f} | {rs.mean():+8.3f} | {rs.sum():+8.2f}")
    print("(انتخاب بهترین RR روی همین داده بیش‌برازش است؛ فقط برای فهمیدن مشکل)")

    # ۳) مدت تا استاپ
    print("\n--- ۳) مدت نگهداری تا خوردن استاپ (کندل ۱۵دقیقه‌ای) ---")
    if len(sl):
        for k in (1, 2, 3, 5, 10):
            print(f"استاپ تا {k:>2} کندل بعد از ورود: {(sl['bars'] <= k).mean() * 100:5.1f}%")
        print(f"میانه: {sl['bars'].median():.0f} کندل")

    # ۴) اندازه استاپ
    print("\n--- ۴) میانگین R به تفکیک اندازه استاپ (درصد قیمت) ---")
    try:
        q = pd.qcut(tr["risk_pct"], 4, duplicates="drop")
        g = tr.groupby(q, observed=True).agg(n=("R", "size"), win=("R", lambda x: (x > 0).mean() * 100),
                                             mean_R=("R", "mean"))
        for idx, row in g.iterrows():
            print(f"{idx.left * 100:.2f}% - {idx.right * 100:.2f}% | معاملات: {int(row['n']):>3} | "
                  f"وین‌ریت: {row['win']:5.1f}% | میانگین R: {row['mean_R']:+.3f}")
    except Exception as exc:
        print(f"(قابل محاسبه نبود: {exc})")

    # ۵) ورود تصادفی
    print(f"\n--- ۵) مقایسه با ورود تصادفی (همان جهت، همان بایاس ۱H، همان فاصله استاپ، RR={st.RR_RATIO:.1f}) ---")
    t_lo = tr["entry_time"].min().value
    t_hi = tr["exit_time"].max().value
    pool = []
    for _, t in tr.iterrows():
        d = arr[t["symbol"]]
        side = t["side"]
        bias = d["bias_long"] if side == "LONG" else d["bias_short"]
        idx = np.arange(len(d["ts_ns"]) - 1)
        km = d["kmap"][idx]
        ok = (d["ts_ns"][idx] >= t_lo) & (d["ts_ns"][idx] <= t_hi) & (km >= 60)
        ok &= bias[np.clip(km, 0, len(bias) - 1)]
        cand = idx[ok]
        if len(cand) == 0:
            continue
        picks = rng.choice(cand, size=samples, replace=True)
        rp = float(t["risk_pct"])
        reward_pct = st.RR_RATIO * (rp + cost) + cost
        for i in picks:
            entry = float(d["o"][i])
            if side == "LONG":
                stop, target = entry * (1 - rp), entry * (1 + reward_pct)
            else:
                stop, target = entry * (1 + rp), entry * (1 - reward_pct)
            _, px, _ = simulate_exit(side, int(i), stop, target, d["o"], d["h"], d["l"], d["c"], max_bars)
            pool.append(trade_r(side, entry, stop, px, cost))

    pool = np.array(pool)
    if len(pool) == 0:
        print("نمونه تصادفی ساخته نشد.")
        return
    strat_mean = tr["R"].mean()
    boots = np.array([rng.choice(pool, size=n, replace=True).mean() for _ in range(2000)])
    pct = (boots < strat_mean).mean() * 100
    print(f"استراتژی: وین‌ریت {(tr['R'] > 0).mean() * 100:.1f}% | میانگین R: {strat_mean:+.3f} | PF: {_pf(tr['R']):.2f}")
    print(f"تصادفی:   وین‌ریت {np.mean(pool > 0) * 100:.1f}% | میانگین R: {pool.mean():+.3f} | PF: {_pf(pool):.2f}")
    print(f"بازه ۹۵٪ میانگین R تصادفی (برای {n} معامله): {np.percentile(boots, 2.5):+.3f} تا {np.percentile(boots, 97.5):+.3f}")
    print(f"میانگین R استراتژی بهتر از {pct:.1f}% نمونه‌های تصادفی است.")
    if pct < 5:
        print("➡️ استراتژی به‌طور معنی‌دار از ورود تصادفی «بدتر» است.")
    elif pct > 95:
        print("➡️ استراتژی به‌طور معنی‌دار از ورود تصادفی بهتر است.")
    else:
        print("➡️ تفاوت معنی‌داری با ورود تصادفی دیده نمی‌شود؛ فیلترهای ICT لبه‌ای اضافه نکرده‌اند.")
    print("(ورودهای تصادفی هم‌بسته‌اند و ۹۰ روز یک رژیم است؛ نتیجه را قطعی نگیر.)")
    print("=" * 56)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90, help="طول بازه بک‌تست به روز")
    ap.add_argument("--symbols", nargs="*", default=DEFAULT_SYMBOLS)
    ap.add_argument("--exchange", default="xt")
    ap.add_argument("--cache-dir", default="data_cache")
    ap.add_argument("--offline", action="store_true", help="فقط از فایل‌های کش استفاده کن")
    ap.add_argument("--risk", type=float, default=0.01, help="ریسک هر معامله (کسری از سرمایه)")
    ap.add_argument("--equity", type=float, default=100.0)
    ap.add_argument("--max-bars", type=int, default=96, help="حداکثر کندل ۱۵دقیقه‌ای نگهداری (96 = 24 ساعت)")
    ap.add_argument("--cooldown", type=int, default=90)
    ap.add_argument("--no-guard", action="store_true", help="بدون SignalGuard")
    ap.add_argument("--out", default="trades.csv")
    ap.add_argument("--no-analysis", action="store_true", help="تحلیل MFE/RR/ورود تصادفی را اجرا نکن")
    ap.add_argument("--samples", type=int, default=100, help="ورود تصادفی به‌ازای هر معامله (در تحلیل)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("در حال دریافت داده تاریخی ...")
    data = load_data(args, args.symbols)
    if not data:
        print("هیچ داده‌ای دریافت نشد.")
        sys.exit(1)

    start_ts = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=args.days)
    if args.offline:
        # در حالت آفلاین، شروع بازه را از آخرین کندل کش حساب کن
        latest = max(f["15m"]["timestamp"].iloc[-1] for f in data.values())
        start_ts = latest - pd.Timedelta(days=args.days)

    print("\nدر حال اجرای بک‌تست (ممکن است چند دقیقه طول بکشد) ...")
    all_trades = []
    total_signals = 0
    total_skipped = 0
    for sym, f in data.items():
        trades, n_sig, skipped = run_symbol(sym, f["15m"], f["1h"], start_ts, args.max_bars,
                                            use_guard=not args.no_guard, cooldown=args.cooldown)
        print(f"{sym:<16} | سیگنال: {n_sig:>3} | معامله: {len(trades):>3}")
        all_trades.extend(trades)
        total_signals += n_sig
        total_skipped += skipped

    print()
    summarize(all_trades, args.equity, args.risk, total_skipped, total_signals)

    if all_trades:
        out = pd.DataFrame(all_trades).sort_values("entry_time")
        out.to_csv(args.out, index=False)
        print(f"\nلیست تک‌تک معاملات در {args.out} ذخیره شد.")

        if not args.no_analysis:
            analyze_trades(all_trades, data, args.max_bars, samples=args.samples, seed=args.seed)


if __name__ == "__main__":
    main()
