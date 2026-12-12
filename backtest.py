import os
import time
import ccxt
import pandas as pd
import numpy as np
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

def calculate_indicators(df):
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['vol_ma'] = df['volume'].rolling(window=20).mean()

    # محاسبه ADX (14) برای تشخیص قدرت روند
    high, low, close = df['high'], df['low'], df['close']
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0.0)
    minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0.0)
    
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).rolling(14).mean() / atr)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).rolling(14).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df['adx'] = dx.rolling(14).mean()
    return df

def test_strategy_1h(df, leverage, tp1_rr=1.8, tp2_rr=3.0, use_adx=False):
    if len(df) < MIN_CANDLES:
        return None

    curr = df.iloc[-2]
    prev = df.iloc[-3]

    if use_adx and (pd.isna(curr['adx']) or curr['adx'] < 20):
        return None

    recent_df = df.iloc[-72:-1]
    highest_price = recent_df['high'].max()
    lowest_price = recent_df['low'].min()
    diff = highest_price - lowest_price

    if diff == 0 or (diff / lowest_price) < 0.030:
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
                    return {'side': 'SHORT', 'entry': entry, 'sl': sl, 'tp1': entry - risk * tp1_rr, 'tp2': entry - risk * tp2_rr, 'liq': entry * (1 + liq_distance)}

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
                    return {'side': 'LONG', 'entry': entry, 'sl': sl, 'tp1': entry + risk * tp1_rr, 'tp2': entry + risk * tp2_rr, 'liq': entry * (1 - liq_distance)}

    return None

def fetch_1h_days(exchange, symbol, days):
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
    all_ohlcv = []
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe="1h", since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            time.sleep(0.1)
        except Exception:
            break
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    if len(df) >= MIN_CANDLES:
        df = calculate_indicators(df)
    return df

def simulate(data_dict, leverage, tp1_rr, tp2_rr, use_adx):
    balance = INITIAL_BALANCE
    wins = losses = total_trades = 0
    peak = INITIAL_BALANCE
    max_dd = 0.0

    for sym, df in data_dict.items():
        if len(df) < MIN_CANDLES + 20:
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
                sig = test_strategy_1h(df.iloc[i-215:i+1], leverage, tp1_rr, tp2_rr, use_adx)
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

def run_optimization():
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    print("در حال دریافت دیتای 90 روزه 1h...", flush=True)
    data_1h = {s: fetch_1h_days(exchange, s, DAYS) for s in SYMBOLS}

    scenarios = [
        ("A: پایه فعلی (15x | RR 1.8/3.0)", 15, 1.8, 3.0, False),
        ("B: تارگت بلندتر (15x | RR 2.0/4.0)", 15, 2.0, 4.0, False),
        ("C: فیلتر روند ADX>20 (15x | RR 1.8/3.0)", 15, 1.8, 3.0, True),
        ("D: ترکیب بهینه (10x | ADX>20 | RR 2.0/4.0)", 10, 2.0, 4.0, True),
    ]

    msg = f"🚀 **بهینه‌سازی استراتژی روی تایم‌فریم 1h ({DAYS} روز)**\n💰 سرمایه اولیه: `$100.00`\n━━━━━━━━━━━━━━━\n"
    for title, lev, tp1, tp2, adx in scenarios:
        bal, net, tr, w, l, wr, dd = simulate(data_1h, lev, tp1, tp2, adx)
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
    run_optimization()
