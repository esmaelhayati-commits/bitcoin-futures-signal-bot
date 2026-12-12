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
RISK_PER_TRADE_PCT = 0.04
LEVERAGE = 15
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

def add_indicators(df):
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    
    # تشخیص Order Block (باکس عرضه و تقاضا) در 40 کندل اخیر
    df['bull_ob'] = df['low'].rolling(40).min()
    df['bear_ob'] = df['high'].rolling(40).max()
    return df

def check_smc_div_signal(df, htf_trend=None):
    if len(df) < MIN_CANDLES:
        return None

    curr = df.iloc[-2]
    prev = df.iloc[-3]
    win = df.iloc[-35:-2]
    
    highest = win['high'].max()
    lowest = win['low'].min()
    diff = highest - lowest
    if diff == 0 or (diff / lowest) < 0.020:
        return None

    liq_dist = (1 / LEVERAGE) * 0.90

    # --- سناریو SHORT: قیمت در ناحیه عرضه (باکس قرمز / فیبو 0.618-0.786) + واگرایی منفی RSI و MACD ---
    if htf_trend in (None, 'DOWN'):
        fib_618 = lowest + diff * 0.618
        in_supply_zone = (curr['high'] >= fib_618) and (curr['high'] >= curr['bear_ob'] * 0.992)
        
        # واگرایی منفی همزمان RSI و MACD در سقف
        p_idx = win['high'].idxmax()
        p_candle = df.loc[p_idx]
        bear_div = (
            (curr['high'] >= p_candle['high'] * 0.996) and
            (curr['rsi'] < p_candle['rsi']) and
            (curr['macd'] < p_candle['macd']) and
            (curr['close'] < curr['open'])
        )

        if in_supply_zone and bear_div:
            entry = curr['close']
            sl_dist = max(0.010, min((highest * 1.003 - entry) / entry, 0.025))
            sl = entry * (1 + sl_dist)
            risk = sl - entry
            return {'side': 'SHORT', 'entry': entry, 'sl': sl, 'tp1': entry - risk * 1.8, 'tp2': entry - risk * 3.0, 'liq': entry * (1 + liq_dist)}

    # --- سناریو LONG: قیمت در ناحیه تقاضا (باکس سبز / فیبو 0.618-0.786) + واگرایی مثبت RSI و MACD ---
    if htf_trend in (None, 'UP'):
        fib_618 = highest - diff * 0.618
        in_demand_zone = (curr['low'] <= fib_618) and (curr['low'] <= curr['bull_ob'] * 1.008)
        
        # واگرایی مثبت همزمان RSI و MACD در کف
        t_idx = win['low'].idxmin()
        t_candle = df.loc[t_idx]
        bull_div = (
            (curr['low'] <= t_candle['low'] * 1.004) and
            (curr['rsi'] > t_candle['rsi']) and
            (curr['macd'] > t_candle['macd']) and
            (curr['close'] > curr['open'])
        )

        if in_demand_zone and bull_div:
            entry = curr['close']
            sl_dist = max(0.010, min((entry - lowest * 0.997) / entry, 0.025))
            sl = entry * (1 - sl_dist)
            risk = entry - sl
            return {'side': 'LONG', 'entry': entry, 'sl': sl, 'tp1': entry + risk * 1.8, 'tp2': entry + risk * 3.0, 'liq': entry * (1 - liq_dist)}

    return None

def fetch_ohlcv_days(exchange, symbol, timeframe, days):
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
    all_ohlcv = []
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1000)
            if not ohlcv: break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            time.sleep(0.1)
        except Exception: break
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    if len(df) >= 50:
        df = add_indicators(df)
    return df

def simulate(data_ltf, data_htf=None):
    balance = INITIAL_BALANCE
    wins = losses = total_trades = 0
    peak = INITIAL_BALANCE
    max_dd = 0.0

    for sym, df in data_ltf.items():
        if len(df) < MIN_CANDLES + 20: continue
        htf_df = data_htf.get(sym) if data_htf else None
        in_pos = False
        pos = {}

        for i in range(MIN_CANDLES, len(df) - 1):
            row = df.iloc[i]
            hi, lo, ts = row['high'], row['low'], row['timestamp']

            if in_pos:
                side, entry, sl, tp1, tp2, liq, margin = pos['side'], pos['entry'], pos['sl'], pos['tp1'], pos['tp2'], pos['liq'], pos['margin']
                exit_p = reason = None
                if side == "LONG":
                    if lo <= liq: exit_p, reason = liq, "LIQ"
                    elif lo <= sl: exit_p, reason = sl, "SL"
                    elif hi >= tp2: exit_p, reason = tp2, "TP2"
                    elif hi >= tp1 and not pos['tp1_hit']:
                        hn = (margin * 0.5) * LEVERAGE
                        balance += ((tp1 - entry) / entry) * hn - (hn * FEE_RATE)
                        pos['margin'] *= 0.5; pos['sl'] = entry; pos['tp1_hit'] = True
                else:
                    if hi >= liq: exit_p, reason = liq, "LIQ"
                    elif hi >= sl: exit_p, reason = sl, "SL"
                    elif lo <= tp2: exit_p, reason = tp2, "TP2"
                    elif lo <= tp1 and not pos['tp1_hit']:
                        hn = (margin * 0.5) * LEVERAGE
                        balance += ((entry - tp1) / entry) * hn - (hn * FEE_RATE)
                        pos['margin'] *= 0.5; pos['sl'] = entry; pos['tp1_hit'] = True

                if exit_p is not None:
                    rn = pos['margin'] * LEVERAGE
                    if reason == "LIQ": pnl = -pos['margin']; losses += 1
                    else:
                        raw = ((exit_p - entry) / entry) * rn if side == "LONG" else ((entry - exit_p) / entry) * rn
                        pnl = raw - (rn * FEE_RATE)
                        if pnl > 0 or pos['tp1_hit']: wins += 1
                        else: losses += 1
                    balance += pnl; total_trades += 1; in_pos = False
                    peak = max(peak, balance)
                    max_dd = max(max_dd, (peak - balance) / peak * 100)
                    if balance <= 5.0: break
            else:
                htf_trend = None
                if htf_df is not None and len(htf_df) > 50:
                    past_htf = htf_df[htf_df['timestamp'] <= ts]
                    if len(past_htf) > 50:
                        last_h = past_htf.iloc[-1]
                        htf_trend = 'UP' if last_h['close'] > last_h['ema50'] else 'DOWN'

                sig = check_smc_div_signal(df.iloc[i-215:i+1], htf_trend)
                if sig:
                    sl_pct = abs(sig['sl'] - sig['entry']) / sig['entry']
                    if sl_pct > 0:
                        margin = min(((balance * RISK_PER_TRADE_PCT) / sl_pct) / LEVERAGE, balance * 0.40)
                        fee = (margin * LEVERAGE) * FEE_RATE
                        if margin >= 1.0 and balance > (margin + fee):
                            balance -= fee; in_pos = True
                            pos = {**sig, 'margin': margin, 'tp1_hit': False}

    wr = (wins / total_trades * 100) if total_trades > 0 else 0
    return balance, balance - INITIAL_BALANCE, total_trades, wins, losses, wr, max_dd

def run_smc_test():
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    print("در حال دانلود دیتای 90 روزه 15m, 1h و 4h...", flush=True)
    data_15m = {s: fetch_ohlcv_days(exchange, s, "15m", DAYS) for s in SYMBOLS}
    data_1h = {s: fetch_ohlcv_days(exchange, s, "1h", DAYS) for s in SYMBOLS}
    data_4h = {s: fetch_ohlcv_days(exchange, s, "4h", DAYS + 15) for s in SYMBOLS}

    scenarios = [
        ("1: تایم 15m + فیلتر 4h + اسمارت مانی و واگرایی", data_15m, data_4h),
        ("2: تایم 1h + فیلتر 4h + اسمارت مانی و واگرایی", data_1h, data_4h),
        ("3: تایم 1h فقط اسمارت مانی و واگرایی (بدون 4h)", data_1h, None),
    ]

    msg = f"🧠 **تست استراتژی چارت شما (SMC + فیبو + واگرایی)**\n💰 سرمایه: `$100` | اهرم: `{LEVERAGE}x` | ریسک: `4%`\n━━━━━━━━━━━━━━━\n"
    for title, d_ltf, d_htf in scenarios:
        bal, net, tr, w, l, wr, dd = simulate(d_ltf, d_htf)
        line = (
            f"🔹 **{title}**\n"
            f"🏦 موجودی: `${bal:.2f}` (`{net:+.2f}$`)\n"
            f"📈 ترید: `{tr}` (برد: `{w}` | باخت: `{l}`)\n"
            f"🎯 وین‌ریت: `{wr:.1f}%` | افت سرمایه: `{dd:.1f}%`\n\n"
        )
        print(line, flush=True)
        msg += line

    send_tg(msg)

if __name__ == "__main__":
    run_smc_test()
