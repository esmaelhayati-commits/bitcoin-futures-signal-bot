import time
import ccxt
import pandas as pd
from strategy import analyze_market, SignalGuard

SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "BNB/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "ADA/USDT:USDT",
    "AVAX/USDT:USDT",
    "LINK/USDT:USDT",
    "LTC/USDT:USDT",
]

INITIAL_BALANCE = 100.0
RISK_PER_TRADE = 0.02
BREAKEVEN_TRIGGER_R = 1.5
FEE_RATE = 0.0005
CANDLE_LIMIT_15M = 1500  # حدود ۱۵ روز دیتای ۱۵ دقیقه از صرافی XT


def fetch_history(exchange, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    all_ohlcv = []
    since = None
    batch = 500
    while len(all_ohlcv) < limit:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=batch)
        if not ohlcv:
            break
        all_ohlcv = ohlcv + all_ohlcv if since else ohlcv
        first_ts = ohlcv[0][0]
        tf_ms = 15 * 60 * 1000 if timeframe == "15m" else 60 * 60 * 1000
        since = first_ts - (batch * tf_ms)
        time.sleep(0.25)
        if len(ohlcv) < batch:
            break

    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    return df.iloc[-limit:].reset_index(drop=True)


def run_backtest():
    exchange = ccxt.xt({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    exchange.load_markets()

    balance = INITIAL_BALANCE
    trades = []
    guard = SignalGuard(cooldown_minutes=90)

    print("در حال دریافت دیتای تاریخی و اجرای بک‌تست ICT + Fibo OTE + Volume...\n")

    for symbol in SYMBOLS:
        try:
            df15 = fetch_history(exchange, symbol, "15m", CANDLE_LIMIT_15M)
            df1 = fetch_history(exchange, symbol, "1h", 500)
        except Exception as e:
            print(f"خطا در دریافت دیتای {symbol}: {e}")
            continue

        open_pos = None
        sym_trades = 0

        for i in range(130, len(df15)):
            bar = df15.iloc[i]
            cur_time = bar["timestamp"]
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])

            # مدیریت پوزیشن باز
            if open_pos is not None:
                side = open_pos["side"]
                entry = open_pos["entry"]
                sl = open_pos["sl"]
                tp = open_pos["tp"]
                risk_dist = open_pos["risk_dist"]
                qty = open_pos["qty"]
                is_be = open_pos["is_be"]

                if side == "LONG":
                    if low <= sl:
                        gross = (sl - entry) * qty
                        fee = (sl * qty) * FEE_RATE
                        net = gross - fee - open_pos["entry_fee"]
                        balance += net
                        trades.append({"symbol": symbol, "side": side, "pnl": net, "reason": "BE" if is_be else "SL"})
                        open_pos = None
                        continue
                    if high >= tp:
                        gross = (tp - entry) * qty
                        fee = (tp * qty) * FEE_RATE
                        net = gross - fee - open_pos["entry_fee"]
                        balance += net
                        trades.append({"symbol": symbol, "side": side, "pnl": net, "reason": "TP"})
                        open_pos = None
                        continue
                    if not is_be and high >= entry + risk_dist * BREAKEVEN_TRIGGER_R:
                        open_pos["sl"] = entry + entry * (FEE_RATE * 2.5)
                        open_pos["is_be"] = True
                else:
                    if high >= sl:
                        gross = (entry - sl) * qty
                        fee = (sl * qty) * FEE_RATE
                        net = gross - fee - open_pos["entry_fee"]
                        balance += net
                        trades.append({"symbol": symbol, "side": side, "pnl": net, "reason": "BE" if is_be else "SL"})
                        open_pos = None
                        continue
                    if low <= tp:
                        gross = (entry - tp) * qty
                        fee = (tp * qty) * FEE_RATE
                        net = gross - fee - open_pos["entry_fee"]
                        balance += net
                        trades.append({"symbol": symbol, "side": side, "pnl": net, "reason": "TP"})
                        open_pos = None
                        continue
                    if not is_be and low <= entry - risk_dist * BREAKEVEN_TRIGGER_R:
                        open_pos["sl"] = entry - entry * (FEE_RATE * 2.5)
                        open_pos["is_be"] = True
                continue

            # اسکن سیگنال جدید
            sub_15 = df15.iloc[i - 125 : i + 1]
            sub_1 = df1[df1["timestamp"] <= cur_time].iloc[-80:]
            if len(sub_1) < 60:
                continue

            sig = analyze_market(sub_15, sub_1, None, symbol=symbol, now=cur_time + pd.Timedelta(minutes=15), only_closed=True)
            if sig.get("signal") in ("LONG", "SHORT") and guard.allow(sig):
                entry = float(sig["entry_price"])
                sl = float(sig["stop_loss"])
                tp = float(sig["take_profit"])
                risk_dist = abs(entry - sl)
                if risk_dist <= 0:
                    continue
                risk_amt = balance * RISK_PER_TRADE
                qty = risk_amt / (risk_dist + entry * FEE_RATE * 2)
                entry_fee = (qty * entry) * FEE_RATE
                open_pos = {
                    "side": sig["signal"],
                    "entry": entry,
                    "sl": sl,
                    "tp": tp,
                    "risk_dist": risk_dist,
                    "qty": qty,
                    "entry_fee": entry_fee,
                    "is_be": False,
                }
                sym_trades += 1

        print(f"{symbol:<15} | تعداد سیگنال یافت‌شده: {sym_trades}")

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] < 0]
    total = len(trades)
    win_rate = (len(wins) / total * 100) if total > 0 else 0.0
    net_pnl = balance - INITIAL_BALANCE
    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    print("\n" + "=" * 48)
    print("📊 نتیجه بک‌تست استراتژی ICT + Fibo OTE + Volume")
    print("=" * 48)
    print(f"موجودی اولیه:      {INITIAL_BALANCE:.2f} USDT")
    print(f"موجودی نهایی:      {balance:.2f} USDT")
    print(f"سود/ضرر خالص:      {net_pnl:+.2f} USDT ({(net_pnl/INITIAL_BALANCE)*100:+.2f}%)")
    print(f"کل معاملات بسته‌شده: {total}")
    print(f"برد: {len(wins)} | باخت: {len(losses)} | وین‌ریت: {win_rate:.1f}%")
    print(f"فاکتور سود (PF):   {pf:.2f}")
    print("=" * 48)


if __name__ == "__main__":
    run_backtest()
