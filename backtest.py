import os
import time
import ccxt
import pandas as pd
import requests

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TG_BASE = "https://" + "api." + "telegram.org/bot"

INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.02
FEE_RATE = 0.0006
DAYS = 90
MIN_CANDLES = 210

SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT"
]

def send_tg(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=15)
    except Exception as e:
        print(f"TG Error: {e}", flush=True)

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def test_strategy(df, leverage, lookback, min_swing_pct):
    if len(df) < MIN_CANDLES:
        return None

    curr = df.iloc[-2]
    prev = df.iloc[-3]

    recent_df = df.iloc[-lookback:-1]
    highest_price = recent_df['high'].max()
    lowest_price = recent_df['low'].min()
    diff = highest_price - lowest_price

    if diff == 0 or (diff / lowest_price) < min_swing_pct:
        return None

    high_idx = recent_df['high'].idxmax()
    low_idx = recent_df['low'].idxmin()
    liq_distance = (1 / leverage) * 0.90

    # SHORT
    if (low_idx > high_idx) and (curr['close'] < curr['ema200']) and (curr['ema50'] < curr['ema200']):
        fib_05 = lowest_price + diff * 0.500
        fib_618 = lowest_price + diff * 0.618
        fib_786 = lowest_price + diff * 0.786

        if ((prev['high'] >= fib_05) or (curr['high'] >= fib_05)) and (curr['close'] < fib_786):
            if (curr['close'] < curr['open']) and (curr['close'] < fib_618):
                if (35 < curr['rsi'] < 60) and (curr['rsi'] < prev['rsi']) and (curr['volume'] > curr['vol_ma']):
                    entry = curr['close']
                    sl_dist = max(0.010, min((fib_786 * 1.002 - entry) / entry, 0.025))
                    sl = entry * (1 + sl_dist)
                    risk = sl - entry
                    return {'side': 'SHORT', 'entry': entry, 'sl': sl, 'tp1': entry - risk * 1.8, 'tp2': entry - risk * 3.0, 'liq': entry * (1 + liq_distance)}

    # LONG
    if (high_idx > low_idx) and (curr['close'] > curr['ema200']) and (curr['ema50'] > curr['ema200']):
        fib_05 = highest_price - diff * 0.500
        fib_618 = highest_price - diff * 0.618
        fib_786 = highest_price - diff * 0.786

        if ((prev['low'] <= fib_05) or (curr['low'] <= fib_05)) and (curr['close'] > fib_786):
            if (curr['close'] > curr['open']) and (curr['close'] > fib_618):
                if (40 < curr['rsi'] < 65) and (curr['rsi'] > prev['rsi']) and (curr['volume'] > curr['vol_ma']):
                    entry = curr['close']
                    sl_dist = max(0.010, min((entry - fib_786 * 0.998) / entry, 0.025))
                    sl = entry * (1 - sl_dist)
                    risk = entry - sl
                    return {'side': 'LONG', 'entry': entry, 'sl': sl, 'tp1': entry + risk * 1.8, 'tp2': entry + risk * 3.0, 'liq': entry * (1 - liq_distance)}

    return None

def fetch_ohlcv_days(exchange, symbol, timeframe, days):
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
    all_ohlcv = []
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            time.sleep(0.12)
        except Exception:
            break
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    if len(df) >= MIN_CANDLES:
        df['rsi'] = calculate_rsi(df['close'], 14)
        df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['vol_ma'] = df['volume'].rolling(window=20).mean()
    return df

def simulate(data_dict, leverage, lookback, min_swing_pct):
    balance = INITIAL_BALANCE
    wins = losses = liqs = total_trades = 0
    peak = INITIAL_BALANCE
    max_dd = 0.0

    for sym, df in data_dict.items():
        if len(df) < MIN_CANDLES + 50:
            continue
        in_pos = False
        pos = {}

        for i in range(MIN_CANDLES, len(df) - 1):
            row = df.iloc[i]
            hi, lo = row['high'], row['low']

            if in_pos:
                side, entry, sl, tp1, tp2, liq, margin = pos['side'], pos['entry'], pos['sl'], pos['tp1'], pos['tp2'], pos['liq'], pos['margin']
                exit_p = reason = None

                if side == "LONG":
                    if lo <= liq: exit_p, reason = liq, "LIQ"
                    elif lo <= sl: exit_p, reason = sl, "SL"
                    elif hi >= tp2: exit_p, reason = tp2, "TP2"
                    elif hi >= tp1 and not pos['tp1_hit']:
                        hn = (margin * 0.5) * leverage
                        balance += ((tp1 - entry) / entry) * hn - (hn * FEE_RATE)
                        pos['margin'] *= 0.5
                        pos['sl'] = entry
                        pos['tp1_hit'] = True
                else:
                    if hi >= liq: exit_p, reason = liq, "LIQ"
                    elif hi >= sl: exit_p, reason = sl, "SL"
                    elif lo <= tp2: exit_p, reason = tp2, "TP2"
                    elif lo <= tp1 and not pos['tp1_hit']:
                        hn = (margin * 0.5) * leverage
                        balance += ((entry - tp1) / entry) * hn - (hn * FEE_RATE)
                        pos['margin'] *= 0.5
                        pos['sl'] = entry
                        pos['tp1_hit'] = True

                if exit_p is not None:
                    rn = pos['margin'] * leverage
                    if reason == "LIQ":
                        pnl = -pos['margin']
                        liqs += 1
                        losses += 1
                    else:
                        raw = ((exit_p - entry) / entry) * rn if side == "LONG" else ((entry - exit_p) / entry) * rn
                        pnl = raw - (rn * FEE_RATE)
                        if pnl > 0 or pos['tp1_hit']: wins += 1
                        else: losses += 1
                    balance += pnl
                    total_trades += 1
                    in_pos = False
                    peak = max(peak, balance)
                    max_dd = max(max_dd, (peak - balance) / peak * 100)
                    if balance <= 5.0:
                        break
            else:
                sig = test_strategy(df.iloc[i-215:i+1], leverage, lookback, min_swing_pct)
                if sig:
                    sl_pct = abs(sig['sl'] - sig['entry']) / sig['entry']
                    if sl_pct > 0:
                        margin = min(((balance * RISK_PER_TRADE_PCT) / sl_pct) / leverage, balance * 0.30)
                        fee = (margin * leverage) * FEE_RATE
                        if margin >= 1.0 and balance > (margin + fee):
                            balance -= fee
                            in_pos = True
                            pos = {**sig, 'margin': margin, 'tp1_hit': False}

    wr = (wins / total_trades * 100) if total_trades > 0 else 0
    net = balance - INITIAL_BALANCE
    return balance, net, total_trades, wins, losses, wr, max_dd

def run_all():
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    print("در حال دانلود دیتای 90 روزه 15m و 1h...", flush=True)
    data_15m = {s: fetch_ohlcv_days(exchange, s, "15m", DAYS) for s in SYMBOLS}
    data_1h = {s: fetch_ohlcv_days(exchange, s, "1h", DAYS) for s in SYMBOLS}

    scenarios = [
        ("سناریو 1: تایم 15m | اهرم 10x", data_15m, 10, 96, 0.022),
        ("سناریو 2: تایم 15m | اهرم 20x", data_15m, 20, 96, 0.022),
        ("سناریو 3: تایم 1h | اهرم 15x", data_1h, 15, 72, 0.030),
    ]

    msg = f"📊 **مقایسه ۳ سناریو در بک‌تست {DAYS} روزه**\n💰 سرمایه اولیه: `$100.00`\n━━━━━━━━━━━━━━━\n"
    for title, dataset, lev, lb, msp in scenarios:
        bal, net, tr, w, l, wr, dd = simulate(dataset, lev, lb, msp)
        line = (
            f"🔹 **{title}**\n"
            f"🏦 موجودی نهایی: `${bal:.2f}` (`{net:+.2f}$`)\n"
            f"📈 ترید: `{tr}` (برد: `{w}` | باخت: `{l}`)\n"
            f"🎯 وین‌ریت: `{wr:.1f}%` | افت سرمایه: `{dd:.1f}%`\n\n"
        )
        print(line, flush=True)
        msg += line

    send_tg(msg)

if __name__ == "__main__":
    run_all()
