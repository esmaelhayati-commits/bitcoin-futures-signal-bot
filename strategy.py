import pandas as pd
import numpy as np

LEVERAGE = 15
LOOKBACK = 40
MIN_CANDLES = 210


def calculate_rsi_sma(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_rsi_ewm(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def calculate_risk_and_liquidation(entry_price, side, swing_extreme, leverage=15):
    liq_distance = (1 / leverage) * 0.90
    min_sl_pct = 0.015
    max_sl_pct = 0.035

    if side == 'SHORT':
        approx_liq = entry_price * (1 + liq_distance)
        raw_sl = swing_extreme * 1.004
        sl_dist = (raw_sl - entry_price) / entry_price
        sl_dist = max(min_sl_pct, min(sl_dist, max_sl_pct))
        stop_loss = entry_price * (1 + sl_dist)

        risk = stop_loss - entry_price
        take_profit_1 = entry_price - (risk * 1.8)
        take_profit_2 = entry_price - (risk * 3.0)
    else:
        approx_liq = entry_price * (1 - liq_distance)
        raw_sl = swing_extreme * 0.996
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


def analyze_fibo_strategy(df, df_4h=None):
    if len(df) < MIN_CANDLES:
        return None

    if df_4h is not None and len(df_4h) >= 55:
        df_4h = df_4h.copy()
        df_4h['ema50'] = df_4h['close'].ewm(span=50, adjust=False).mean()
        last_4h = df_4h.iloc[-2]
        htf_trend = 'UP' if last_4h['close'] > last_4h['ema50'] else 'DOWN'
    else:
        return None

    df = df.copy()
    df['rsi_sma'] = calculate_rsi_sma(df['close'], 14)
    df['rsi_ewm'] = calculate_rsi_ewm(df['close'], 14)
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['bull_ob'] = df['low'].rolling(40).min()

    curr = df.iloc[-2]
    win = df.iloc[-LOOKBACK:-2]

    highest_price = win['high'].max()
    lowest_price = win['low'].min()
    diff = highest_price - lowest_price

    if diff == 0 or (diff / lowest_price) < 0.018:
        return None

    div_tol = 0.990

    # سناریو 1: SHORT (منطق جدید و سودده از تست دوم)
    if htf_trend == 'DOWN' and (diff / lowest_price) >= 0.022:
        fib_levels = {
            '0.0': lowest_price,
            '0.382': lowest_price + diff * 0.382,
            '0.5': lowest_price + diff * 0.500,
            '0.618': lowest_price + diff * 0.618,
            '0.786': lowest_price + diff * 0.786,
            '1.0': highest_price
        }

        p_idx = win['high'].idxmax()
        p_candle = df.loc[p_idx]

        bear_div = (
            (curr['high'] >= p_candle['high'] * div_tol) and
            (p_candle['rsi_ewm'] > 60) and
            (curr['rsi_ewm'] < p_candle['rsi_ewm'] - 2) and
            (curr['macd'] < p_candle['macd']) and
            (curr['close'] < curr['open']) and
            (curr['close'] < fib_levels['0.786'])
        )

        if bear_div:
            actual_swing_high = max(highest_price, curr['high'])
            risk_data = calculate_risk_and_liquidation(curr['close'], 'SHORT', actual_swing_high, LEVERAGE)
            return {
                'side': 'SHORT',
                'entry': round(curr['close'], 6),
                'fib_levels': fib_levels,
                **risk_data
            }

    # سناریو 2: LONG (منطق اصلی با +4.0 std edge از تست اول + اصلاح استاپ‌لاس)
    if htf_trend == 'UP':
        fib_levels = {
            '0.0': highest_price,
            '0.382': highest_price - diff * 0.382,
            '0.5': highest_price - diff * 0.500,
            '0.618': highest_price - diff * 0.618,
            '0.786': highest_price - diff * 0.786,
            '1.0': lowest_price
        }

        in_demand_zone = (curr['low'] <= fib_levels['0.5']) and (curr['low'] <= curr['bull_ob'] * 1.012)
        t_idx = win['low'].idxmin()
        t_candle = df.loc[t_idx]

        bull_div = (
            (curr['low'] <= t_candle['low'] * (2 - div_tol)) and
            (curr['rsi_sma'] > t_candle['rsi_sma']) and
            (curr['macd'] > t_candle['macd']) and
            (curr['close'] > curr['open'])
        )

        if in_demand_zone and bull_div:
            actual_swing_low = min(lowest_price, curr['low'])
            risk_data = calculate_risk_and_liquidation(curr['close'], 'LONG', actual_swing_low, LEVERAGE)
            return {
                'side': 'LONG',
                'entry': round(curr['close'], 6),
                'fib_levels': fib_levels,
                **risk_data
            }

    return None
