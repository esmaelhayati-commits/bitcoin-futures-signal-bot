import json
import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger("ict_strategy")

# --- تنظیمات استراتژی ---
STRATEGY_VERSION = "7.3-TrendDip-ADX-15m"
MIN_CANDLES = 100

ATR_PERIOD = 14
RR_RATIO = 1.5  # نسبت ریسک به ریوارد کاهش یافت
STOP_LOSS_ATR_MULT = 1.5

# تنظیمات فیلترها
RSI_PERIOD = 14
EMA_FAST = 9
EMA_SLOW = 21
ADX_PERIOD = 14
ADX_THRESHOLD = 25  # حداقل قدرت روند
VOL_MULTIPLIER = 1.5  # حجم باید ۵۰٪ بیشتر از میانگین باشد

FEE_PCT_PER_SIDE = 0.0005
SLIPPAGE_PCT_PER_SIDE = 0.0002
ROUND_TRIP_COST_PCT = 2 * (FEE_PCT_PER_SIDE + SLIPPAGE_PCT_PER_SIDE)

DEFAULT_MAX_STALE_CANDLES = 2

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

def hold(code: str, reason: str, **extra) -> dict:
    res = {"signal": "HOLD", "side": "HOLD", "code": code, "confidence": 0, "reason": reason, "strategy_version": STRATEGY_VERSION}
    res.update(extra)
    return res

def analyze_market(df_15m, df_1h=None, df_4h=None, symbol: str = None, now=None, only_closed: bool = True, max_stale_candles=DEFAULT_MAX_STALE_CANDLES) -> dict:
    try:
        now_ts = _resolve_now(now)
        d = validate_data(df_15m, 15)
        if only_closed:
            d = drop_unclosed(d, 15, now_ts)
        if len(d) < MIN_CANDLES:
            return hold("HOLD_INSUFFICIENT_DATA", "تعداد کندل کافی نیست", symbol=symbol)
        if max_stale_candles is not None:
            if is_stale(d, 15, now_ts, max_stale_candles):
                return hold("HOLD_STALE_DATA", "داده بازار کهنه است", symbol=symbol)

        # محاسبه EMA
        d['ema_fast'] = d['close'].ewm(span=EMA_FAST, adjust=False).mean()
        d['ema_slow'] = d['close'].ewm(span=EMA_SLOW, adjust=False).mean()
        
        # محاسبه RSI
        delta = d['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(RSI_PERIOD).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(RSI_PERIOD).mean()
        rs = gain / loss
        d['rsi'] = 100 - (100 / (1 + rs))
        
        # محاسبه ATR
        d['atr'] = calculate_atr(d)

        # محاسبه ADX
        d['tr'] = np.maximum(d['high'] - d['low'], np.maximum(abs(d['high'] - d['close'].shift(1)), abs(d['low'] - d['close'].shift(1))))
        d['up_move'] = d['high'] - d['high'].shift(1)
        d['down_move'] = d['low'].shift(1) - d['low']
        d['plus_dm'] = np.where((d['up_move'] > d['down_move']) & (d['up_move'] > 0), d['up_move'], 0)
        d['minus_dm'] = np.where((d['down_move'] > d['up_move']) & (d['down_move'] > 0), d['down_move'], 0)
        d['plus_di'] = 100 * (d['plus_dm'].ewm(alpha=1/ADX_PERIOD, adjust=False).mean() / d['tr'].ewm(alpha=1/ADX_PERIOD, adjust=False).mean())
        d['minus_di'] = 100 * (d['minus_dm'].ewm(alpha=1/ADX_PERIOD, adjust=False).mean() / d['tr'].ewm(alpha=1/ADX_PERIOD, adjust=False).mean())
        d['dx'] = 100 * abs(d['plus_di'] - d['minus_di']) / (d['plus_di'] + d['minus_di'])
        d['adx'] = d['dx'].ewm(alpha=1/ADX_PERIOD, adjust=False).mean()

        # حجم
        d['vol_sma'] = d['volume'].rolling(20).mean().shift(1)

        last = d.iloc[-1]
        prev = d.iloc[-2]
        price = float(last['close'])
        atr = float(last['atr'])
        
        if not np.isfinite(atr) or atr <= 0:
            return hold("HOLD_INVALID_ATR", "مقدار ATR نامعتبر است", symbol=symbol)

        vol_ratio = float(last['volume']) / max(float(last['vol_sma']), 1e-9) if np.isfinite(last['vol_sma']) else 0

        common = {
            "symbol": symbol, "entry": price, "entry_price": price, "atr": atr,
            "vol_ratio": round(vol_ratio, 2), "adx": round(float(last['adx']), 2),
            "candle_time": last['timestamp'].isoformat(), "strategy_version": STRATEGY_VERSION, "risk_reward": RR_RATIO,
        }

        # شرایط سیگنال با فیلترهای جدید
        long_condition = (
            last['ema_fast'] > last['ema_slow'] and
            prev['rsi'] < 40 and 
            last['rsi'] > 40 and 
            last['rsi'] < 55 and
            last['adx'] > ADX_THRESHOLD and
            vol_ratio > VOL_MULTIPLIER
        )

        short_condition = (
            last['ema_fast'] < last['ema_slow'] and
            prev['rsi'] > 60 and 
            last['rsi'] < 60 and 
            last['rsi'] > 45 and
            last['adx'] > ADX_THRESHOLD and
            vol_ratio > VOL_MULTIPLIER
        )

        if long_condition:
            sl = price - (atr * STOP_LOSS_ATR_MULT)
            risk = price - sl
            cost = price * ROUND_TRIP_COST_PCT
            reward = RR_RATIO * (risk + cost) + cost
            tp = price + reward
            return {
                **common, "signal": "LONG", "side": "LONG", "code": "SIGNAL_TREND_DIP_LONG",
                "stop": sl, "stop_loss": sl, "target": tp, "take_profit": tp,
                "risk_dist": risk, "cost_pct": ROUND_TRIP_COST_PCT, "zone_id": f"LONG:TREND_DIP:{round(price, 4)}",
                "confidence": 80, "reason": "روند صعودی + بازگشت RSI + تایید ADX و حجم (15m)",
            }

        if short_condition:
            sl = price + (atr * STOP_LOSS_ATR_MULT)
            risk = sl - price
            cost = price * ROUND_TRIP_COST_PCT
            reward = RR_RATIO * (risk + cost) + cost
            tp = price - reward
            return {
                **common, "signal": "SHORT", "side": "SHORT", "code": "SIGNAL_TREND_DIP_SHORT",
                "stop": sl, "stop_loss": sl, "target": tp, "take_profit": tp,
                "risk_dist": risk, "cost_pct": ROUND_TRIP_COST_PCT, "zone_id": f"SHORT:TREND_DIP:{round(price, 4)}",
                "confidence": 80, "reason": "روند نزولی + بازگشت RSI + تایید ADX و حجم (15m)",
            }

        return hold("HOLD_WAIT", "در انتظار شرایط بازگشت در روند", **common)

    except Exception as exc:
        logger.exception("analyze_market failed for %s", symbol)
        return hold("HOLD_RUNTIME_ERROR", f"خطای داخلی تحلیل: {exc}", symbol=symbol)

def generate_signal(df_15m, df_1h=None, df_4h=None, symbol=None, now=None, only_closed=True, max_stale_candles=DEFAULT_MAX_STALE_CANDLES):
    return analyze_market(df_15m, df_1h, df_4h, symbol, now=now, only_closed=only_closed, max_stale_candles=max_stale_candles)

class SignalGuard:
    def __init__(self, cooldown_minutes: int = 45, path: str = None):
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
