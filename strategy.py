import pandas as pd
import numpy as np

LEVERAGE = 25
LOOKBACK = 100

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_risk_and_liquidation(entry_price, side, swing_extreme, leverage=25):
    """
    مدیریت دقیق ریسک و لیکوئیدیشن برای اهرم 25
    فاصله لیکوئیدیشن در اهرم 25 حدود 3.6% است.
    حد ضرر حداکثر روی 1.4% (35% مارجین) یا پشت سطح فیبوناچی 0.786 تنظیم می‌شود تا هرگز لیکوئید نشود.
    """
    liq_distance = (1 / leverage) * 0.90  # ~3.6% فاصله لیکوئید شدن (مارجین ایزوله)
    max_sl_pct = 0.014  # حداکثر 1.4% فاصله تا استاپ‌لاس

    if side == 'SHORT':
        approx_liq = entry_price * (1 + liq_distance)
        raw_sl = swing_extreme * 1.002  # کمی بالاتر از سقف موج
        max_sl = entry_price * (1 + max_sl_pct)
        stop_loss = min(raw_sl, max_sl)  # انتخاب ایمن‌ترین حد ضرر نزدیک‌تر
        risk = stop_loss - entry_price
        take_profit_1 = entry_price - (risk * 1.5)  # ریسک به ریوارد 1 به 1.5
        take_profit_2 = entry_price - (risk * 2.5)  # ریسک به ریوارد 1 به 2.5
    else:  # LONG
        approx_liq = entry_price * (1 - liq_distance)
        raw_sl = swing_extreme * 0.998  # کمی پایین‌تر از کف موج
        max_sl = entry_price * (1 - max_sl_pct)
        stop_loss = max(raw_sl, max_sl)
        risk = entry_price - stop_loss
        take_profit_1 = entry_price + (risk * 1.5)
        take_profit_2 = entry_price + (risk * 2.5)

    # محاسبه درصد ریسک روی مارجین با اهرم 25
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
    بررسی فیبوناچی در تایم‌فریم 5 دقیقه + تاییدیه ریزش (SHORT) یا صعود (LONG)
    """
    if len(df) < LOOKBACK:
        return None

    df = df.copy()
    df['rsi'] = calculate_rsi(df['close'], 14)
    df['vol_ma'] = df['volume'].rolling(window=20).mean()

    # بررسی کندل بسته شده قبلی (iloc[-2]) برای جلوگیری از سیگنال ناپایدار روی کندل باز
    curr = df.iloc[-2]
    prev = df.iloc[-3]

    recent_df = df.iloc[-LOOKBACK:-1]
    highest_price = recent_df['high'].max()
    lowest_price = recent_df['low'].min()
    diff = highest_price - lowest_price

    # فیلتر نوسان: اگر دامنه نوسان کل موج کمتر از 1.2% باشد، مناسب اهرم 25 نیست
    if diff == 0 or (diff / lowest_price) < 0.012:
        return None

    high_idx = recent_df['high'].idxmax()
    low_idx = recent_df['low'].idxmin()

    # سناریو 1: روند نزولی و تشخیص ریزش (SHORT) روی پولبک به فیبوناچی
    if low_idx > high_idx:
        fib_levels = {
            '0.0': lowest_price,
            '0.382': lowest_price + diff * 0.382,
            '0.5': lowest_price + diff * 0.500,
            '0.618': lowest_price + diff * 0.618,
            '0.786': lowest_price + diff * 0.786,
            '1.0': highest_price
        }

        # شرط ورود شورت (ریزش):
        # 1. قیمت به ناحیه طلایی فیبو (0.5 تا 0.618) پولبک زده باشد
        # 2. کندل تایید نزولی بسته شود و زیر 0.618 یا 0.500 باشد
        # 3. تاییدیه مومنتوم: RSI زیر 65 و رو به پایین باشد + حجم کندل ریزشی مناسب باشد
        touched_zone = (prev['high'] >= fib_levels['0.5']) or (curr['high'] >= fib_levels['0.5'])
        rejected_down = (curr['close'] < curr['open']) and (curr['close'] < fib_levels['0.618'])
        momentum_ok = (curr['rsi'] < 65) and (curr['rsi'] < prev['rsi']) and (curr['volume'] > curr['vol_ma'] * 0.8)

        if touched_zone and rejected_down and momentum_ok:
            risk_data = calculate_risk_and_liquidation(curr['close'], 'SHORT', fib_levels['0.786'], LEVERAGE)
            return {
                'side': 'SHORT',
                'entry': round(curr['close'], 6),
                'fib_levels': fib_levels,
                **risk_data
            }

    # سناریو 2: روند صعودی و تشخیص برگشت به بالا (LONG) روی اصلاح فیبوناچی
    elif high_idx > low_idx:
        fib_levels = {
            '0.0': highest_price,
            '0.382': highest_price - diff * 0.382,
            '0.5': highest_price - diff * 0.500,
            '0.618': highest_price - diff * 0.618,
            '0.786': highest_price - diff * 0.786,
            '1.0': lowest_price
        }

        touched_zone = (prev['low'] <= fib_levels['0.5']) or (curr['low'] <= fib_levels['0.5'])
        bounced_up = (curr['close'] > curr['open']) and (curr['close'] > fib_levels['0.618'])
        momentum_ok = (curr['rsi'] > 35) and (curr['rsi'] > prev['rsi']) and (curr['volume'] > curr['vol_ma'] * 0.8)

        if touched_zone and bounced_up and momentum_ok:
            risk_data = calculate_risk_and_liquidation(curr['close'], 'LONG', fib_levels['0.786'], LEVERAGE)
            return {
                'side': 'LONG',
                'entry': round(curr['close'], 6),
                'fib_levels': fib_levels,
                **risk_data
            }

    return None
