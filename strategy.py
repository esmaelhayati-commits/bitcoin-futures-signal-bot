import pandas as pd
import numpy as np

LEVERAGE = 25
LOOKBACK = 120

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_risk_and_liquidation(entry_price, side, swing_extreme, leverage=25):
    """
    مدیریت بهینه ریسک و لیکوئیدیشن برای اهرم 25
    حداقل فاصله SL روی 0.6% و حداکثر روی 1.5% تنظیم می‌شود تا اسپایک‌های 5 دقیقه استاپ را نزنند.
    """
    liq_distance = (1 / leverage) * 0.90  # ~3.6% فاصله لیکوئیدیشن
    min_sl_pct = 0.006  # حداقل 0.6% فاصله برای جلوگیری از استاپ خوردن با شدو
    max_sl_pct = 0.015  # حداکثر 1.5% فاصله برای جلوگیری از لیکوئیدیشن

    if side == 'SHORT':
        approx_liq = entry_price * (1 + liq_distance)
        raw_sl = swing_extreme * 1.002
        sl_dist = (raw_sl - entry_price) / entry_price
        sl_dist = max(min_sl_pct, min(sl_dist, max_sl_pct))
        stop_loss = entry_price * (1 + sl_dist)

        risk = stop_loss - entry_price
        take_profit_1 = entry_price - (risk * 1.8)
        take_profit_2 = entry_price - (risk * 3.0)
    else:
        approx_liq = entry_price * (1 - liq_distance)
        raw_sl = swing_extreme * 0.998
        sl_dist = (entry_price - raw_sl) / entry_price
        sl_dist = max(min_sl_pct, min(sl_dist, max_sl_pct))
        stop_loss = entry_price * (1 - sl_dist)

        risk = entry_price - stop_loss
        take_profit_1 = entry_price + (risk * 1.8)
        take_profit_2 = entry_price + (risk * 3.0)

    sl_pct = abs(stop_loss - entry_price) / entry_price * 100
    margin_risk_pct = round(sl_pct * leverage, 1)

    return {
        'liq': round(approx_liq, 6),
        'sl': round(stop_loss, 6),
        'tp1': round(take_profit_1, 6),
        'tp2': round(take_profit_2, 6),
        'margin_risk_pct': margin_risk_pct
    }

def analyze_fibo_strategy(df):
    """
    استراتژی فیبوناچی هم‌جهت با روند اصلی (EMA 200) + تاییدیه مومنتوم و حجم
    """
    if len(df) < 210:
        return None

    df = df.copy()
    df['rsi'] = calculate_rsi(df['close'], 14)
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['vol_ma'] = df['volume'].rolling(window=20).mean()

    curr = df.iloc[-2]
    prev = df.iloc[-3]

    recent_df = df.iloc[-LOOKBACK:-1]
    highest_price = recent_df['high'].max()
    lowest_price = recent_df['low'].min()
    diff = highest_price - lowest_price

    # فیلتر نوسان: موج باید حداقل 1.8% دامنه حرکتی داشته باشد تا کارمزدها را پوشش دهد
    if diff == 0 or (diff / lowest_price) < 0.018:
        return None

    high_idx = recent_df['high'].idxmax()
    low_idx = recent_df['low'].idxmin()

    # سناریو 1: روند نزولی قوی (زیر EMA200 و EMA50) + پولبک به فیبوناچی برای پوزیشن SHORT
    is_downtrend = (curr['close'] < curr['ema200']) and (curr['ema50'] < curr['ema200'])
    if (low_idx > high_idx) and is_downtrend:
        fib_levels = {
            '0.0': lowest_price,
            '0.382': lowest_price + diff * 0.382,
            '0.5': lowest_price + diff * 0.500,
            '0.618': lowest_price + diff * 0.618,
            '0.786': lowest_price + diff * 0.786,
            '1.0': highest_price
        }

        touched_zone = (prev['high'] >= fib_levels['0.5']) or (curr['high'] >= fib_levels['0.5'])
        not_broken_786 = curr['close'] < fib_levels['0.786']
        rejected_down = (curr['close'] < curr['open']) and (curr['close'] < fib_levels['0.618'])
        momentum_ok = (35 < curr['rsi'] < 58) and (curr['rsi'] < prev['rsi']) and (curr['volume'] > curr['vol_ma'] * 1.1)

        if touched_zone and not_broken_786 and rejected_down and momentum_ok:
            risk_data = calculate_risk_and_liquidation(curr['close'], 'SHORT', fib_levels['0.786'], LEVERAGE)
            return {
                'side': 'SHORT',
                'entry': round(curr['close'], 6),
                'fib_levels': fib_levels,
                **risk_data
            }

    # سناریو 2: روند صعودی قوی (بالای EMA200 و EMA50) + اصلاح به فیبوناچی برای پوزیشن LONG
    is_uptrend = (curr['close'] > curr['ema200']) and (curr['ema50'] > curr['ema200'])
    if (high_idx > low_idx) and is_uptrend:
        fib_levels = {
            '0.0': highest_price,
            '0.382': highest_price - diff * 0.382,
            '0.5': highest_price - diff * 0.500,
            '0.618': highest_price - diff * 0.618,
            '0.786': highest_price - diff * 0.786,
            '1.0': lowest_price
        }

        touched_zone = (prev['low'] <= fib_levels['0.5']) or (curr['low'] <= fib_levels['0.5'])
        not_broken_786 = curr['close'] > fib_levels['0.786']
        bounced_up = (curr['close'] > curr['open']) and (curr['close'] > fib_levels['0.618'])
        momentum_ok = (42 < curr['rsi'] < 65) and (curr['rsi'] > prev['rsi']) and (curr['volume'] > curr['vol_ma'] * 1.1)

        if touched_zone and not_broken_786 and bounced_up and momentum_ok:
            risk_data = calculate_risk_and_liquidation(curr['close'], 'LONG', fib_levels['0.786'], LEVERAGE)
            return {
                'side': 'LONG',
                'entry': round(curr['close'], 6),
                'fib_levels': fib_levels,
                **risk_data
            }

    return None
