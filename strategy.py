
import numpy as np
import pandas as pd

LEVERAGE = 20
LOOKBACK = 40
MIN_CANDLES = 210

MIN_SL_PCT = 0.015
MAX_SL_PCT = 0.035

ADX_MIN = 23
RSI_MIN = 50
RSI_MAX = 72


def calculate_rsi_ewm(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.where(avg_loss != 0, 100)
    rsi = rsi.where(
        ~((avg_gain == 0) & (avg_loss == 0)),
        50
    )

    return rsi


def calculate_atr(df, period=14):
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()

    tr = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    return tr.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()


def calculate_adx(df, period=14):
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()

    tr = pd.concat(
        [high_low, high_close, low_close],
        axis=1
    ).max(axis=1)

    up_move = df["high"].diff()
    down_move = -df["low"].diff()

    plus_dm = pd.Series(
        np.where(
            (up_move > down_move) & (up_move > 0),
            up_move,
            0.0
        ),
        index=df.index
    )

    minus_dm = pd.Series(
        np.where(
            (down_move > up_move) & (down_move > 0),
            down_move,
            0.0
        ),
        index=df.index
    )

    tr_smooth = tr.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    plus_di = 100 * (
        plus_dm.ewm(
            alpha=1 / period,
            adjust=False
        ).mean()
        / tr_smooth.replace(0, np.nan)
    )

    minus_di = 100 * (
        minus_dm.ewm(
            alpha=1 / period,
            adjust=False
        ).mean()
        / tr_smooth.replace(0, np.nan)
    )

    denominator = (plus_di + minus_di).replace(0, np.nan)

    dx = (
        (plus_di - minus_di).abs()
        / denominator
    ) * 100

    return dx.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()


def calculate_risk_and_liquidation(
    entry_price,
    side,
    swing_extreme,
    leverage=LEVERAGE,
    atr=None
):
    values = [entry_price, swing_extreme, leverage]

    if not all(np.isfinite(v) for v in values):
        return None

    if entry_price <= 0 or swing_extreme <= 0 or leverage <= 0:
        return None

    side = str(side).upper()

    if side not in ("LONG", "SHORT"):
        return None

    liq_distance = (1 / leverage) * 0.90

    if side == "LONG":
        approx_liq = entry_price * (1 - liq_distance)

        buffer = (
            atr * 0.20
            if atr is not None and np.isfinite(atr) and atr > 0
            else entry_price * 0.004
        )

        raw_sl = swing_extreme - buffer
        sl_dist = (entry_price - raw_sl) / entry_price

        if not np.isfinite(sl_dist):
            return None

        sl_dist = max(MIN_SL_PCT, min(sl_dist, MAX_SL_PCT))

        stop_loss = entry_price * (1 - sl_dist)
        risk = entry_price - stop_loss

        take_profit_1 = entry_price + risk * 1.8
        take_profit_2 = entry_price + risk * 3.0

    else:
        approx_liq = entry_price * (1 + liq_distance)

        buffer = (
            atr * 0.20
            if atr is not None and np.isfinite(atr) and atr > 0
            else entry_price * 0.004
        )

        raw_sl = swing_extreme + buffer
        sl_dist = (raw_sl - entry_price) / entry_price

        if not np.isfinite(sl_dist):
            return None

        sl_dist = max(MIN_SL_PCT, min(sl_dist, MAX_SL_PCT))

        stop_loss = entry_price * (1 + sl_dist)
        risk = stop_loss - entry_price

        take_profit_1 = entry_price - risk * 1.8
        take_profit_2 = entry_price - risk * 3.0

    if not all(np.isfinite(v) for v in [
        approx_liq, stop_loss, take_profit_1, take_profit_2
    ]):
        return None

    if side == "LONG":
        if not (0 < approx_liq < stop_loss < entry_price < take_profit_1 < take_profit_2):
            return None
    else:
        if not (0 < take_profit_2 < take_profit_1 < entry_price < stop_loss < approx_liq):
            return None

    sl_pct = abs(stop_loss - entry_price) / entry_price * 100

    return {
        "liq": round(float(approx_liq), 8),
        "sl": round(float(stop_loss), 8),
        "tp1": round(float(take_profit_1), 8),
        "tp2": round(float(take_profit_2), 8),
        "margin_risk_pct": round(sl_pct * leverage, 2),
    }


def _make_fib_levels(highest_price, lowest_price, side):
    diff = highest_price - lowest_price

    if not np.isfinite(diff) or diff <= 0:
        return {}

    if side == "SHORT":
        return {
            "0.0": lowest_price,
            "0.382": lowest_price + diff * 0.382,
            "0.5": lowest_price + diff * 0.500,
            "0.618": lowest_price + diff * 0.618,
            "0.786": lowest_price + diff * 0.786,
            "1.0": highest_price,
        }

    return {
        "0.0": highest_price,
        "0.382": highest_price - diff * 0.382,
        "0.5": highest_price - diff * 0.500,
        "0.618": highest_price - diff * 0.618,
        "0.786": highest_price - diff * 0.786,
        "1.0": lowest_price,
    }


def _valid_ohlcv(df, minimum):
    required = {"high", "low", "close"}

    if df is None or not isinstance(df, pd.DataFrame):
        return False

    if not required.issubset(df.columns) or len(df) < minimum:
        return False

    values = df[["high", "low", "close"]].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        return False

    if (values <= 0).any():
        return False

    if (df["high"] < df["low"]).any():
        return False

    return True


def analyze_fibo_strategy(df, df_htf=None):
    """
    BOS + RSI + EMA50 در تایم‌فریم بالاتر + ADX
    فقط LONG

    df: تایم‌فریم اصلی، مثلاً 15m
    df_htf: تایم‌فریم بالاتر، مثلاً 1h

    آخرین ردیف هر دو دیتافریم باید کندل باز باشد.
    تحلیل روی کندل بسته‌شده با iloc[-2] انجام می‌شود.
    """

    if not _valid_ohlcv(df, MIN_CANDLES):
        return None

    if not _valid_ohlcv(df_htf, 55):
        return None

    df = df.copy()
    df_htf = df_htf.copy()

    df_htf["ema50"] = df_htf["close"].ewm(
        span=50,
        adjust=False
    ).mean()

    last_htf = df_htf.iloc[-2]

    if pd.isna(last_htf["close"]) or pd.isna(last_htf["ema50"]):
        return None

    if last_htf["close"] <= last_htf["ema50"]:
        return None

    df["rsi"] = calculate_rsi_ewm(df["close"], 14)
    df["atr"] = calculate_atr(df, 14)
    df["adx"] = calculate_adx(df, 14)

    curr = df.iloc[-2]
    win = df.iloc[-LOOKBACK:-2]

    if len(win) < 10:
        return None

    atr = float(curr["atr"])
    adx = float(curr["adx"])
    rsi = float(curr["rsi"])

    if not all(np.isfinite(v) for v in [atr, adx, rsi]):
        return None

    if atr <= 0 or adx < ADX_MIN:
        return None

    if not (RSI_MIN < rsi < RSI_MAX):
        return None

    highest_price = float(win["high"].max())
    lowest_price = float(win["low"].min())

    if highest_price <= lowest_price:
        return None

    pivot_win = df.iloc[-23:-3]

    if len(pivot_win) < 10:
        return None

    swing_high = float(pivot_win["high"].max())
    swing_low = float(pivot_win["low"].min())
    entry = float(curr["close"])

    # شکست سقف ساختاری در جهت روند صعودی
    if entry <= swing_high:
        return None

    risk_data = calculate_risk_and_liquidation(
        entry_price=entry,
        side="LONG",
        swing_extreme=swing_low,
        leverage=LEVERAGE,
        atr=atr
    )

    if not risk_data:
        return None

    return {
        "side": "LONG",
        "strategy": "BOS_RSI",
        "entry": round(entry, 8),
        "fib_levels": _make_fib_levels(
            highest_price,
            lowest_price,
            "LONG"
        ),
        **risk_data,
    }
