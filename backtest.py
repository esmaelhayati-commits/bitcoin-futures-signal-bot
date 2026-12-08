import time
import ccxt
import pandas as pd
import numpy as np
from strategy import analyze_fibo_strategy, LEVERAGE, LOOKBACK

INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.05  # ریسک 5% از کل حساب در هر معامله (5 دلار از 100 دلار)
FEE_RATE = 0.0006          # کارمزد مجموع ورود و خروج (Taker Fee)
DAYS_BACK = 90
TIMEFRAME = '5m'

TEST_SYMBOLS = [
    'BTC/USDT:USDT',
    'ETH/USDT:USDT',
    'SOL/USDT:USDT',
    'XRP/USDT:USDT',
    'DOGE/USDT:USDT'
]

def fetch_90_days_data(exchange, symbol, days=90):
    now = exchange.milliseconds()
    since = now - (days * 24 * 60 * 60 * 1000)
    all_ohlcv = []

    print(f"در حال دانلود داده‌های {days} روز اخیر برای {symbol}...", flush=True)
    while since < now:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            last_ts = ohlcv[-1][0]
            if last_ts <= since:
                break
            since = last_ts + (5 * 60 * 1000)
            time.sleep(0.1)
        except Exception as e:
            print(f"خطا در دریافت داده {symbol}: {e}", flush=True)
            break

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def fast_scan_signals(df):
    """محاسبه برداری (Vectorized) سیگنال‌ها با سرعت 50 برابر بیشتر"""
    n = len(df)
    signals = [None] * n

    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    rsi = (100 - (100 / (1 + rs))).to_numpy()
    vol_ma = df['volume'].rolling(window=20).mean().to_numpy()

    opens = df['open'].to_numpy()
    highs = df['high'].to_numpy()
    lows = df['low'].to_numpy()
    closes = df['close'].to_numpy()
    volumes = df['volume'].to_numpy()

    for i in range(LOOKBACK, n):
        curr_idx = i - 1
        prev_idx = i - 2

        win_highs = highs[i - LOOKBACK : i - 1]
        win_lows = lows[i - LOOKBACK : i - 1]

        highest_price = np.max(win_highs)
        lowest_price = np.min(win_lows)
        diff = highest_price - lowest_price

        if diff == 0 or (diff / lowest_price) < 0.012:
            continue

        high_rel_idx = np.argmax(win_highs)
        low_rel_idx = np.argmin(win_lows)

        if low_rel_idx > high_rel_idx:
            fib_05 = lowest_price + diff * 0.500
            fib_618 = lowest_price + diff * 0.618
            fib_786 = lowest_price + diff * 0.786

            touched = (highs[prev_idx] >= fib_05) or (highs[curr_idx] >= fib_05)
            rejected = (closes[curr_idx] < opens[curr_idx]) and (closes[curr_idx] < fib_618)
            mom = (rsi[curr_idx] < 65) and (rsi[curr_idx] < rsi[prev_idx]) and (volumes[curr_idx] > vol_ma[curr_idx] * 0.8)

            if touched and rejected and mom:
                window_df = df.iloc[i - LOOKBACK : i + 1]
                signals[i] = analyze_fibo_strategy(window_df)

        elif high_rel_idx > low_rel_idx:
            fib_05 = highest_price - diff * 0.500
            fib_618 = highest_price - diff * 0.618
            fib_786 = highest_price - diff * 0.786

            touched = (lows[prev_idx] <= fib_05) or (lows[curr_idx] <= fib_05)
            bounced = (closes[curr_idx] > opens[curr_idx]) and (closes[curr_idx] > fib_618)
            mom = (rsi[curr_idx] > 35) and (rsi[curr_idx] > rsi[prev_idx]) and (volumes[curr_idx] > vol_ma[curr_idx] * 0.8)

            if touched and bounced and mom:
                window_df = df.iloc[i - LOOKBACK : i + 1]
                signals[i] = analyze_fibo_strategy(window_df)

    return signals

def run_backtest():
    exchange = ccxt.xt({
        'enableRateLimit': True,
        'options': {'defaultType': 'swap'}
    })
    exchange.load_markets()

    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0

    total_trades = 0
    wins = 0
    losses = 0
    liquidations = 0

    for symbol in TEST_SYMBOLS:
        df = fetch_90_days_data(exchange, symbol, DAYS_BACK)
        if len(df) < LOOKBACK + 50:
            print(f"داده کافی برای {symbol} یافت نشد.", flush=True)
            continue

        print(f"در حال پردازش سریع {len(df)} کندل برای {symbol}...", flush=True)
        precomputed_signals = fast_scan_signals(df)

        highs = df['high'].to_numpy()
        lows = df['low'].to_numpy()
        active_pos = None

        for i in range(LOOKBACK, len(df)):
            c_high = highs[i]
            c_low = lows[i]

            if active_pos is not None:
                side = active_pos['side']
                entry = active_pos['entry']
                sl = active_pos['sl']
                tp1 = active_pos['tp1']
                tp2 = active_pos['tp2']
                liq = active_pos['liq']
                margin = active_pos['margin']
                notional = margin * LEVERAGE

                exit_price = None
                reason = None

                if side == 'LONG':
                    if c_low <= liq:
                        exit_price = liq
                        reason = 'LIQUIDATED'
                    elif c_low <= sl:
                        exit_price = sl
                        reason = 'SL'
                    elif c_high >= tp2:
                        exit_price = tp2
                        reason = 'TP2'
                    elif c_high >= tp1 and not active_pos['tp1_hit']:
                        half_notional = notional * 0.5
                        pnl_half = ((tp1 - entry) / entry) * half_notional - (half_notional * FEE_RATE)
                        balance += pnl_half
                        active_pos['margin'] *= 0.5
                        active_pos['sl'] = entry
                        active_pos['tp1_hit'] = True

                elif side == 'SHORT':
                    if c_high >= liq:
                        exit_price = liq
                        reason = 'LIQUIDATED'
                    elif c_high >= sl:
                        exit_price = sl
                        reason = 'SL'
                    elif c_low <= tp2:
                        exit_price = tp2
                        reason = 'TP2'
                    elif c_low <= tp1 and not active_pos['tp1_hit']:
                        half_notional = notional * 0.5
                        pnl_half = ((entry - tp1) / entry) * half_notional - (half_notional * FEE_RATE)
                        balance += pnl_half
                        active_pos['margin'] *= 0.5
                        active_pos['sl'] = entry
                        active_pos['tp1_hit'] = True

                if exit_price is not None:
                    rem_notional = active_pos['margin'] * LEVERAGE
                    if reason == 'LIQUIDATED':
                        pnl = -active_pos['margin']
                        liquidations += 1
                        losses += 1
                    else:
                        if side == 'LONG':
                            raw_pnl = ((exit_price - entry) / entry) * rem_notional
                        else:
                            raw_pnl = ((entry - exit_price) / entry) * rem_notional
                        pnl = raw_pnl - (rem_notional * FEE_RATE)

                        if pnl > 0 or active_pos['tp1_hit']:
                            wins += 1
                        else:
                            losses += 1

                    balance += pnl
                    total_trades += 1

                    if balance > peak_balance:
                        peak_balance = balance
                    dd = ((peak_balance - balance) / peak_balance) * 100
                    if dd > max_drawdown:
                        max_drawdown = dd

                    active_pos = None

                    if balance <= 5.0:
                        print("حساب در بک‌تست به زیر ۵ دلار رسید! توقف شبیه‌سازی.", flush=True)
                        break

            if active_pos is None and balance > 5.0:
                signal = precomputed_signals[i]
                if signal:
                    sl_distance_pct = abs(signal['sl'] - signal['entry']) / signal['entry']
                    if sl_distance_pct > 0:
                        risk_amount = balance * RISK_PER_TRADE_PCT
                        notional_size = risk_amount / sl_distance_pct
                        margin_used = min(notional_size / LEVERAGE, balance * 0.30)

                        active_pos = {
                            'side': signal['side'],
                            'entry': signal['entry'],
                            'sl': signal['sl'],
                            'tp1': signal['tp1'],
                            'tp2': signal['tp2'],
                            'liq': signal['liq'],
                            'margin': margin_used,
                            'tp1_hit': False
                        }

    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    net_profit = balance - INITIAL_BALANCE
    net_profit_pct = (net_profit / INITIAL_BALANCE) * 100

    print("\n" + "=" * 50, flush=True)
    print(f"📊 نتیجه نهایی بک‌تست {DAYS_BACK} روزه (تایم‌فریم {TIMEFRAME} | اهرم {LEVERAGE}x)", flush=True)
    print("=" * 50, flush=True)
    print(f"💰 سرمایه اولیه:          ${INITIAL_BALANCE:.2f}", flush=True)
    print(f"💵 موجودی نهایی:          ${balance:.2f}", flush=True)
    print(f"📈 سود/ضرر خالص:          ${net_profit:+.2f} ({net_profit_pct:+.2f}%)", flush=True)
    print(f"🔢 تعداد کل معاملات:      {total_trades}", flush=True)
    print(f"✅ معاملات موفق (Win):    {wins}", flush=True)
    print(f"❌ معاملات ناموفق (Loss): {losses}", flush=True)
    print(f"💀 تعداد لیکوئید شدن:     {liquidations}", flush=True)
    print(f"🎯 نرخ برد (Win Rate):    {win_rate:.2f}%", flush=True)
