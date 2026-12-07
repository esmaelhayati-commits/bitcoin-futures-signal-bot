import json
import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger("ict_strategy")

# --- تنظیمات استراتژی برای تایم‌فریم 4 ساعته ---
STRATEGY_VERSION = "10.0-4H-Final"
MIN_CANDLES = 100  # برای 4 ساعته، 100 کندل کافی است

ATR_PERIOD = 14
RR_RATIO = 1.5
STOP_LOSS_ATR_MULT = 1.5

RSI_PERIOD = 14
EMA_FAST = 9
EMA_SLOW = 21

FEE_PCT_PER_SIDE = 0.0005
SLIPPAGE_PCT_PER_SIDE = 0.0002
ROUND_TRIP_COST_PCT = 2 * (FEE_PCT_PER_SIDE + SLIPPAGE_PCT_PER_SIDE)

DEFAULT_MAX_STALE_CANDLES = 2
TF_MINUTES = 240  # 4 ساعت = 240 دقیقه

def _to_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=True)
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        med = num.dropna().abs().median()
        if med > 1e17: unit = "ns"
        elif med > 1e14: unit = "us"
        elif med > 1e11: unit = "ms"
        else: unit = "s"
        return pd.to_datetime(num, unit=unit, utc=True, errors="coerce")
    return pd.to_datetime(s, utc=True, errors="coerce")

def _resolve_now(now=None) -> pd.Timestamp:
    ts = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts

def validate_data(df: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    required = ["open", "high", "low", "close", "volume"]
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a DataFrame")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    out = df.copy()
    if "timestamp" not in out.columns:
        if isinstance(out.index, pd.DatetimeIndex):
            out["timestamp"] = out.index
        else:
            raise ValueError("A 'timestamp' column (or DatetimeIndex) is required")
    out["timestamp"] = _to_datetime(out["timestamp"])
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates(subset=["timestamp"])
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
    out = out[
        (out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0) & (out["close"] > 0)
        & (out["volume"] >= 0) & (out["high"] >= out["low"])
    ].reset_index(drop=True)
    return out[["timestamp"] + required]

def drop_unclosed(df: pd.DataFrame, tf_minutes: int, now=None) -> pd.DataFrame:
    now = _resolve_now(now)
    if len(df) and df["timestamp"].iloc[-1] + pd.Timedelta(minutes=tf_minutes) > now:
        return df.iloc[:-1].reset_index(drop=True)
    return df

def is_stale(df: pd.DataFrame, tf_minutes: int, now: pd.Timestamp, max_candles: int) -> bool:
    if not len(df):
        return True
    close_time = df["timestamp"].iloc[-1] + pd.Timedelta(minutes=tf_minutes)
    return (now - close_time) > pd.Timedelta(minutes=tf_minutes * max_candles)

def calculate_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()

def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def hold(code: str, reason: str, **extra) -> dict:
    res = {"signal": "HOLD", "side": "HOLD", "code": code, "confidence": 0, "reason": reason, "strategy_version": STRATEGY_VERSION}
    res.update(extra)
    return res

def analyze_market(df_15m, df_1h=None, df_4h=None, symbol: str = None, now=None, only_closed: bool = True, max_stale_candles=DEFAULT_MAX_STALE_CANDLES) -> dict:
    try:
        now_ts = _resolve_now(now)
        d = validate_data(df_15m, TF_MINUTES)
        if only_closed:
            d = drop_unclosed(d, TF_MINUTES, now_ts)
        if len(d) < MIN_CANDLES:
            return hold("HOLD_INSUFFICIENT_DATA", "تعداد کندل کافی نیست", symbol=symbol)
        if max_stale_candles is not None:
            if is_stale(d, TF_MINUTES, now_ts, max_stale_candles):
                return hold("HOLD_STALE_DATA", "داده بازار کهنه است", symbol=symbol)

        d['ema_fast'] = d['close'].ewm(span=EMA_FAST, adjust=False).mean()
        d['ema_slow'] = d['close'].ewm(span=EMA_SLOW, adjust=False).mean()
        
        delta = d['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(RSI_PERIOD).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(RSI_PERIOD).mean()
        rs = gain / loss
        d['rsi'] = 100 - (100 / (1 + rs))
        
        d['atr'] = calculate_atr(d)

        macd_line, signal_line, histogram = calculate_macd(d)
        d['macd_hist'] = histogram

        last = d.iloc[-1]
        prev = d.iloc[-2]
        price = float(last['close'])
        atr = float(last['atr'])
        
        if not np.isfinite(atr) or atr <= 0:
            return hold("HOLD_INVALID_ATR", "مقدار ATR نامعتبر است", symbol=symbol)

        common = {
            "symbol": symbol, "entry": price, "entry_price": price, "atr": atr,
            "candle_time": last['timestamp'].isoformat(), "strategy_version": STRATEGY_VERSION, "risk_reward": RR_RATIO,
        }

        # شرایط سیگنال (همان منطق 15 دقیقه، اما در 4 ساعته)
        long_condition = (
            last['ema_fast'] > last['ema_slow'] and
            prev['rsi'] < 50 and last['rsi'] > 50 and
            last['macd_hist'] > 0 and last['macd_hist'] > prev['macd_hist']
        )

        short_condition = (
            last['ema_fast'] < last['ema_slow'] and
            prev['rsi'] > 50 and last['rsi'] < 50 and
            last['macd_hist'] < 0 and last['macd_hist'] < prev['macd_hist']
        )

        if long_condition:
            sl = price - (atr * STOP_LOSS_ATR_MULT)
            risk = price - sl
            cost = price * ROUND_TRIP_COST_PCT
            reward = RR_RATIO * (risk + cost) + cost
            tp = price + reward
            return {
                **common, "signal": "LONG", "side": "LONG", "code": "SIGNAL_4H_LONG",
                "stop": sl, "stop_loss": sl, "target": tp, "take_profit": tp,
                "risk_dist": risk, "cost_pct": ROUND_TRIP_COST_PCT, "zone_id": f"LONG:4H:{round(price, 4)}",
                "confidence": 80, "reason": "سیگنال 4 ساعته: EMA + RSI + MACD",
            }

        if short_condition:
            sl = price + (atr * STOP_LOSS_ATR_MULT)
            risk = sl - price
            cost = price * ROUND_TRIP_COST_PCT
            reward = RR_RATIO * (risk + cost) + cost
            tp = price - reward
            return {
                **common, "signal": "SHORT", "side": "SHORT", "code": "SIGNAL_4H_SHORT",
                "stop": sl, "stop_loss": sl, "target": tp, "take_profit": tp,
                "risk_dist": risk, "cost_pct": ROUND_TRIP_COST_PCT, "zone_id": f"SHORT:4H:{round(price, 4)}",
                "confidence": 80, "reason": "سیگنال 4 ساعته: EMA + RSI + MACD",
            }

        return hold("HOLD_WAIT", "در انتظار شرایط سیگنال", **common)

    except Exception as exc:
        logger.exception("analyze_market failed for %s", symbol)
        return hold("HOLD_RUNTIME_ERROR", f"خطای داخلی تحلیل: {exc}", symbol=symbol)

def generate_signal(df_15m, df_1h=None, df_4h=None, symbol=None, now=None, only_closed=True, max_stale_candles=DEFAULT_MAX_STALE_CANDLES):
    return analyze_market(df_15m, df_1h, df_4h, symbol, now=now, only_closed=only_closed, max_stale_candles=max_stale_candles)

class SignalGuard:
    def __init__(self, cooldown_minutes: int = 240, path: str = None):
        self.cooldown = pd.Timedelta(minutes=cooldown_minutes)
        self.path = path
        self.state = {}
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.state = json.load(f)
            except Exception:
                logger.exception("could not load guard state")

    @staticmethod
    def _key(result: dict) -> str:
        return f"{result.get('symbol')}:{result['side']}"

    def check(self, result: dict) -> bool:
        if result.get("signal") not in ("LONG", "SHORT"):
            return False
        t = pd.Timestamp(result["candle_time"])
        last = self.state.get(self._key(result))
        if last:
            if last.get("zone") == result.get("zone_id"):
                return False
            if t - pd.Timestamp(last["time"]) < self.cooldown:
                return False
        return True

    def commit(self, result: dict) -> None:
        if result.get("signal") not in ("LONG", "SHORT"):
            return
        t = pd.Timestamp(result["candle_time"])
        self.state[self._key(result)] = {"time": t.isoformat(), "zone": result.get("zone_id")}
        self._save()

    def _save(self) -> None:
        if not self.path:
            return
        tmp = f"{self.path}.tmp"
        try:
            folder = os.path.dirname(self.path)
            if folder:
                os.makedirs(folder, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except Exception:
            logger.exception("could not save guard state")
