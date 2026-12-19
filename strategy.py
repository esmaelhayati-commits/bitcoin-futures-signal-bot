import pandas as pd
import numpy as np

LEVERAGE = 15
LOOKBACK = 40
MIN_CANDLES = 210


def calculate_rsi_sma(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_rsi_ewm(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_atr(df, period=14):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def calculate_adx(df, period=14):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    up_move = df['high'].diff()
    down_move = -df['low'].diff()

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    tr_smooth = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, adjust=False).mean() / tr_smooth.replace(0, np.nan))
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, adjust=False).mean() / tr_smooth.replace(0, np.nan))

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
    return dx.ewm(alpha=1 / period, adjust=False).mean()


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


def _make_fib_levels(highest_price, lowest_price, side):
    diff = highest_price - lowest_price
    if side == 'SHORT':
        return {
            '0.0': lowest_price,
            '0.382': lowest_price + diff * 0.382,
            '0.5': lowest_price + diff * 0.500,
            '0.618': lowest_price + diff * 0.618,
            '0.786': lowest_price + diff * 0.786,
            '1.0': highest_price
        }
    return {
        '0.0': highest_price,
        '0.382': highest_price - diff * 0.382,
        '0.5': highest_price - diff * 0.500,
        '0.618': highest_price - diff * 0.618,
        '0.786': highest_price - diff * 0.786,
        '1.0': lowest_price
    }


def analyze_fibo_strategy(df, df_4h=None):
    """
    سیستم ۳ لایه با فیلتر رژیم ADX:
    - ADX >= 23: استراتژی‌های رونددار (1. پولبک به EMA50 + کندل تایید | 2. شکست ساختار BOS + RSI)
    - ADX < 20 : استراتژی رنج (3. بازگشت به میانگین با بولینگر باند + RSI)
    """
    if len(df) < MIN_CANDLES:
        return None

    # فیلتر روند تایم‌فریم بالاتر (1h در backtest.py و 4h در bot.py)
    if df_4h is not None and len(df_4h) >= 55:
        df_4h = df_4h.copy()
        df_4h['ema50'] = df_4h['close'].ewm(span=50, adjust=False).mean()
        last_4h = df_4h.iloc[-2]
        htf_trend = 'UP' if last_4h['close'] > last_4h['ema50'] else 'DOWN'
    else:
        return None

    df = df.copy()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['rsi'] = calculate_rsi_ewm(df['close'], 14)
    df['atr'] = calculate_atr(df, 14)
    df['adx'] = calculate_adx(df, 14)

    # بولینگر باند (20, 2) برای استراتژی رنج
    df['bb_mid'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2.0 * df['bb_std']
    df['bb_lower'] = df['bb_mid'] - 2.0 * df['bb_std']

    curr = df.iloc[-2]
    prev = df.iloc[-3]
    win = df.iloc[-LOOKBACK:-2]

    atr = curr['atr']
    adx = curr['adx']
    if pd.isna(atr) or pd.isna(adx) or atr == 0:
        return None

    highest_price = win['high'].max()
    lowest_price = win['low'].min()
    if highest_price - lowest_price == 0:
        return None

    # الگوهای کندلی (Engulfing & Pinbar) روی کندل بسته‌شده curr
    body = abs(curr['close'] - curr['open'])
    lower_wick = min(curr['open'], curr['close']) - curr['low']
    upper_wick = curr['high'] - max(curr['open'], curr['close'])

    bull_engulf = (
        prev['close'] < prev['open'] and
        curr['close'] > curr['open'] and
        curr['close'] >= prev['open'] and
        curr['open'] <= prev['close']
    )
    bear_engulf = (
        prev['close'] > prev['open'] and
        curr['close'] < curr['open'] and
        curr['close'] <= prev['open'] and
        curr['open'] >= prev['close']
    )
    bull_pin = (body > 0) and (lower_wick > body * 2.0) and (upper_wick < body)
    bear_pin = (body > 0) and (upper_wick > body * 2.0) and (lower_wick < body)

    # پیوت‌های اخیر بدون نگاه به آینده برای BOS (۲۰ کندل قبل از curr)
    pivot_win = df.iloc[-23:-3]
    swing_high = pivot_win['high'].max()
    swing_low = pivot_win['low'].min()

    # ==========================================================
    # لایه ۱ و ۲: رژیم رونددار (ADX >= 23)
    # ==========================================================
    if adx >= 23:
        zone = 0.35 * atr

        # --- استراتژی 1: پولبک به EMA50 با تایید کندلی ---
        if htf_trend == 'UP' and curr['close'] > curr['ema200'] and curr['ema50'] > curr['ema200']:
            touched_ema = (curr['low'] <= curr['ema50'] + zone) and (curr['close'] >= curr['ema50'] - zone)
            if touched_ema and (bull_engulf or bull_pin):
                risk_data = calculate_risk_and_liquidation(curr['close'], 'LONG', curr['low'], LEVERAGE)
                return {
                    'side': 'LONG',
                    'strategy': 'EMA_Pullback',
                    'entry': round(curr['close'], 6),
                    'fib_levels': _make_fib_levels(highest_price, lowest_price, 'LONG'),
                    **risk_data
                }

        if htf_trend == 'DOWN' and curr['close'] < curr['ema200'] and curr['ema50'] < curr['ema200']:
            touched_ema = (curr['high'] >= curr['ema50'] - zone) and (curr['close'] <= curr['ema50'] + zone)
            if touched_ema and (bear_engulf or bear_pin):
                risk_data = calculate_risk_and_liquidation(curr['close'], 'SHORT', curr['high'], LEVERAGE)
                return {
                    'side': 'SHORT',
                    'strategy': 'EMA_Pullback',
                    'entry': round(curr['close'], 6),
                    'fib_levels': _make_fib_levels(highest_price, lowest_price, 'SHORT'),
                    **risk_data
                }

        # --- استراتژی 2: شکست ساختار (BOS) + RSI ---
        if htf_trend == 'UP' and curr['close'] > swing_high and (50 < curr['rsi'] < 72):
            risk_data = calculate_risk_and_liquidation(curr['close'], 'LONG', swing_high - atr, LEVERAGE)
            return {
                'side': 'LONG',
                'strategy': 'BOS_RSI',
                'entry': round(curr['close'], 6),
                'fib_levels': _make_fib_levels(highest_price, lowest_price, 'LONG'),
                **risk_data
            }

        if htf_trend == 'DOWN' and curr['close'] < swing_low and (28 < curr['rsi'] < 50):
            risk_data = calculate_risk_and_liquidation(curr['close'], 'SHORT', swing_low + atr, LEVERAGE)
            return {
                'side': 'SHORT',
                'strategy': 'BOS_RSI',
                'entry': round(curr['close'], 6),
                'fib_levels': _make_fib_levels(highest_price, lowest_price, 'SHORT'),
                **risk_data
            }

    # ==========================================================
    # لایه ۳: رژیم رنج و بازگشت به میانگین (ADX < 20)
    # ==========================================================
    elif adx < 20:
        if curr['low'] <= curr['bb_lower'] and curr['rsi'] < 35 and curr['close'] > curr['open']:
            risk_data = calculate_risk_and_liquidation(curr['close'], 'LONG', curr['low'], LEVERAGE)
            return {
                'side': 'LONG',
                'strategy': 'Mean_Reversion',
                'entry': round(curr['close'], 6),
                'fib_levels': _make_fib_levels(highest_price, lowest_price, 'LONG'),
                **risk_data
            }

        if curr['high'] >= curr['bb_upper'] and curr['rsi'] > 65 and curr['close'] < curr['open']:
            risk_data = calculate_risk_and_liquidation(curr['close'], 'SHORT', curr['high'], LEVERAGE)
            return {
                'side': 'SHORT',
                'strategy': 'Mean_Reversion',
                'entry': round(curr['close'], 6),
                'fib_levels': _make_fib_levels(highest_price, lowest_price, 'SHORT'),
                **risk_data
            }

    return None
