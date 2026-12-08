import time
import ccxt
import pandas as pd
import numpy as np
from strategy import analyze_fibo_strategy, LEVERAGE, LOOKBACK, MIN_CANDLES

INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.02
FEE_RATE = 0.0006
DAYS_BACK = 90
TIMEFRAME = '5m'
TEST_SYMBOLS = ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT', 'XRP/USDT:USDT', 'DOGE/USDT:USDT']

def fetch_data(exchange, symbol):
    now = exchange.milliseconds()
    since = now - (DAYS_BACK * 24 * 60 * 60 * 1000)
    all_ohlcv = []
    print(f"Fetching {symbol}...", flush=True)
    while since < now:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=since, limit=1000)
        if not ohlcv:
            break
        all_ohlcv.extend(ohlcv)
        if ohlcv[-1][0] <= since:
            break
        since = ohlcv[-1][0] + 300000
        time.sleep(0.1)
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    return df.drop_duplicates(subset=['timestamp']).reset_index(drop=True)

def run_backtest():
    print("START BACKTEST", flush=True)
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    exchange.load_markets()

    balance = INITIAL_BALANCE
    peak = INITIAL_BALANCE
    max_dd = 0.0
    trades = wins = losses = liqs = 0

    for symbol in TEST_SYMBOLS:
        df = fetch_data(exchange, symbol)
        if len(df) < MIN_CANDLES + 50:
            continue

        highs = df['high'].to_numpy()
        lows = df['low'].to_numpy()
        closes = df['close'].to_numpy()
        opens = df['open'].to_numpy()
        volumes = df['volume'].to_numpy()

        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rsi = (100 - (100 / (1 + (gain / loss)))).to_numpy()
        ema200 = df['close'].ewm(span=200, adjust=False).mean().to_numpy()
        ema50 = df['close'].ewm(span=50, adjust=False).mean().to_numpy()
        vol_ma = df['volume'].rolling(20).mean().to_numpy()

        pos = None
        for i in range(MIN_CANDLES, len(df)):
            if pos:
                exit_p = None
                reason = None
                if pos['side'] == 'LONG':
                    if lows[i] <= pos['liq']: exit_p, reason = pos['liq'], 'LIQ'
                    elif lows[i] <= pos['sl']: exit_p, reason = pos['sl'], 'SL'
                    elif highs[i] >= pos['tp2']: exit_p, reason = pos['tp2'], 'TP2'
                    elif highs[i] >= pos['tp1'] and not pos['tp1_hit']:
                        half_n = pos['margin'] * LEVERAGE * 0.5
                        balance += ((pos['tp1'] - pos['entry']) / pos['entry']) * half_n - (half_n * FEE_RATE)
                        pos['margin'] *= 0.5
                        pos['sl'] = pos['entry']
                        pos['tp1_hit'] = True
                else:
                    if highs[i] >= pos['liq']: exit_p, reason = pos['liq'], 'LIQ'
                    elif highs[i] >= pos['sl']: exit_p, reason = pos['sl'], 'SL'
                    elif lows[i] <= pos['tp2']: exit_p, reason = pos['tp2'], 'TP2'
                    elif lows[i] <= pos['tp1'] and not pos['tp1_hit']:
                        half_n = pos['margin'] * LEVERAGE * 0.5
                        balance += ((pos['entry'] - pos['tp1']) / pos['entry']) * half_n - (half_n * FEE_RATE)
                        pos['margin'] *= 0.5
                        pos['sl'] = pos['entry']
                        pos['tp1_hit'] = True

                if exit_p is not None:
                    rem_n = pos['margin'] * LEVERAGE
                    if reason == 'LIQ':
                        pnl = -pos['margin']
                        liqs += 1
                        losses += 1
                    else:
                        raw = ((exit_p - pos['entry']) / pos['entry']) * rem_n if pos['side'] == 'LONG' else ((pos['entry'] - exit_p) / pos['entry']) * rem_n
                        pnl = raw - (rem_n * FEE_RATE)
                        if pnl > 0 or pos['tp1_hit']: wins += 1
                        else: losses += 1
                    balance += pnl
                    trades += 1
                    peak = max(peak, balance)
                    max_dd = max(max_dd, ((peak - balance) / peak) * 100)
                    pos = None
                    if balance <= 5.0: break

            if not pos and balance > 5.0:
                c, p = i - 1, i - 2
                wh, wl = highs[i - LOOKBACK : i - 1], lows[i - LOOKBACK : i - 1]
                hi, lo = np.max(wh), np.min(wl)
                diff = hi - lo
                if diff == 0 or (diff / lo) < 0.018: continue
                h_idx, l_idx = np.argmax(wh), np.argmin(wl)
                down = (closes[c] < ema200[c]) and (ema50[c] < ema200[c])
                up = (closes[c] > ema200[c]) and (ema50[c] > ema200[c])

                cond_s = (l_idx > h_idx) and down and ((highs[p] >= lo + diff*0.5) or (highs[c] >= lo + diff*0.5)) and (closes[c] < lo + diff*0.786) and (closes[c] < opens[c]) and (closes[c] < lo + diff*0.618) and (35 < rsi[c] < 58) and (rsi[c] < rsi[p]) and (volumes[c] > vol_ma[c]*1.1)
                cond_l = (h_idx > l_idx) and up and ((lows[p] <= hi - diff*0.5) or (lows[c] <= hi - diff*0.5)) and (closes[c] > hi - diff*0.786) and (closes[c] > opens[c]) and (closes[c] > hi - diff*0.618) and (42 < rsi[c] < 65) and (rsi[c] > rsi[p]) and (volumes[c] > vol_ma[c]*1.1)

                if cond_s or cond_l:
                    sig = analyze_fibo_strategy(df.iloc[i - MIN_CANDLES : i + 1])
                    if sig:
                        sl_pct = abs(sig['sl'] - sig['entry']) / sig['entry']
                        if sl_pct > 0:
                            margin = min(((balance * RISK_PER_TRADE_PCT) / sl_pct) / LEVERAGE, balance * 0.30)
                            pos = {'side': sig['side'], 'entry': sig['entry'], 'sl': sig['sl'], 'tp1': sig['tp1'], 'tp2': sig['tp2'], 'liq': sig['liq'], 'margin': margin, 'tp1_hit': False}

    wr = (wins / trades * 100) if trades > 0 else 0
    net = balance - INITIAL_BALANCE
    print("\n" + "="*45, flush=True)
    print(f"90-DAY RESULT | {TIMEFRAME} | {LEVERAGE}x", flush=True)
    print(f"Initial: ${INITIAL_BALANCE:.2f} -> Final: ${balance:.2f}", flush=True)
    print(f"Net PnL: ${net:+.2f} ({(net/INITIAL_BALANCE)*100:+.2f}%)", flush=True)
    print(f"Trades: {trades} | Wins: {wins} | Losses: {losses} | Liq: {liqs}", flush=True)
    print(f"Win Rate: {wr:.2f}% | Max DD: {max_dd:.2f}%", flush=True)
    print("="*45, flush=True)

run_backtest()
