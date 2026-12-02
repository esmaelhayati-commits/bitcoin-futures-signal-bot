import json
import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger("ict_strategy")

STRATEGY_VERSION = "6.4"
MIN_CANDLES = 120

ATR_PERIOD = 14
SWING_LOOKBACK = 4
MIN_IMPULSE_ATR = 1.5
VOL_MULTIPLIER = 1.35
FIBO_MIN = 0.618
FIBO_MAX = 0.786
MIN_STOP_ATR = 0.4
MAX_STOP_ATR = 1.7
STOP_BUFFER_ATR = 0.2
RR_RATIO = 2.0

FEE_PCT_PER_SIDE = 0.0005
SLIPPAGE_PCT_PER_SIDE = 0.0002
ROUND_TRIP_COST_PCT = 2 * (FEE_PCT_PER_SIDE + SLIPPAGE_PCT_PER_SIDE)

# حداکثر تعداد کندل مجاز بین زمان بسته‌شدن آخرین کندل و «الان» (برای لایو).
# در بک‌تست حتماً max_stale_candles=None بدهید.
DEFAULT_MAX_STALE_CANDLES = 2


def _to_datetime(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=True)
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        med = num.dropna().abs().median()
        if med > 1e17:
            unit = "ns"
        elif med > 1e14:
            unit = "us"
        elif med > 1e11:
            unit = "ms"
        else:
            unit = "s"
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
    """True اگر آخرین کندل بسته‌شده بیشتر از max_candles کندل از «الان» عقب باشد."""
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


def find_swings(df: pd.DataFrame, lb: int = SWING_LOOKBACK):
    swing_highs = []
    swing_lows = []
    highs = df["high"].values
    lows = df["low"].values

    for i in range(lb, len(df) - lb):
        if highs[i] == np.max(highs[i - lb : i + lb + 1]):
            swing_highs.append((i, float(highs[i])))
        if lows[i] == np.min(lows[i - lb : i + lb + 1]):
            swing_lows.append((i, float(lows[i])))
    return swing_highs, swing_lows


def has_fvg_in_zone(df: pd.DataFrame, start_idx: int, end_idx: int, side: str, z_low: float, z_high: float) -> bool:
    for i in range(max(2, start_idx), min(len(df), end_idx + 1)):
        if side == "LONG":
            gap_low = float(df["high"].iloc[i - 2])
            gap_high = float(df["low"].iloc[i])
            if gap_high > gap_low and max(gap_low, z_low) <= min(gap_high, z_high):
                return True
        else:
            gap_high = float(df["low"].iloc[i - 2])
            gap_low = float(df["high"].iloc[i])
            if gap_high > gap_low and max(gap_low, z_low) <= min(gap_high, z_high):
                return True
    return False


def hold(code: str, reason: str, **extra) -> dict:
    res = {
        "signal": "HOLD", "side": "HOLD", "code": code, "confidence": 0,
        "reason": reason, "strategy_version": STRATEGY_VERSION,
    }
    res.update(extra)
    return res


def analyze_market(
    df_15m,
    df_1h,
    df_4h=None,  # فعلاً استفاده نمی‌شود (فقط برای سازگاری امضا)
    symbol: str = None,
    now=None,
    only_closed: bool = True,
    max_stale_candles=DEFAULT_MAX_STALE_CANDLES,
) -> dict:
    try:
        now_ts = _resolve_now(now)

        d15 = validate_data(df_15m, 15)
        d1 = validate_data(df_1h, 60)

        if only_closed:
            d15 = drop_unclosed(d15, 15, now_ts)
            d1 = drop_unclosed(d1, 60, now_ts)

        if len(d15) < MIN_CANDLES or len(d1) < 60:
            return hold("HOLD_INSUFFICIENT_DATA", "تعداد کندل کافی نیست", symbol=symbol)

        # فیکس ۵: چک داده کهنه (برای لایو؛ در بک‌تست max_stale_candles=None بدهید)
        if max_stale_candles is not None:
            if is_stale(d15, 15, now_ts, max_stale_candles) or is_stale(d1, 60, now_ts, max_stale_candles):
                return hold("HOLD_STALE_DATA", "داده بازار کهنه است (آخرین کندل بسته‌شده خیلی قدیمی است)", symbol=symbol)

        # 1. Higher Timeframe (1H) Trend & Momentum Slope
        ema20_1h_s = d1["close"].ewm(span=20, adjust=False).mean()
        ema50_1h_s = d1["close"].ewm(span=50, adjust=False).mean()
        ema20_1h = float(ema20_1h_s.iloc[-1])
        ema20_1h_prev = float(ema20_1h_s.iloc[-3])
        ema50_1h = float(ema50_1h_s.iloc[-1])
        close_1h = float(d1["close"].iloc[-1])

        bias_long = (close_1h > ema20_1h > ema50_1h) and (ema20_1h > ema20_1h_prev)
        bias_short = (close_1h < ema20_1h < ema50_1h) and (ema20_1h < ema20_1h_prev)

        if not bias_long and not bias_short:
            return hold("HOLD_NEUTRAL_1H", "روند ۱H بدون شیب یا خنثی است", symbol=symbol)

        # 2. 15m ATR & Volume
        atr_series = calculate_atr(d15)
        atr_15 = float(atr_series.iloc[-1])
        # فیکس ۶: میانگین حجم ۲۰ کندل «قبلی» (بدون خود کندل جاری)
        vol_sma = d15["volume"].rolling(20).mean().shift(1)

        if not np.isfinite(atr_15) or atr_15 <= 0:
            return hold("HOLD_INVALID_ATR", "مقدار ATR نامعتبر است", symbol=symbol)

        recent = d15.iloc[-45:].reset_index(drop=True)
        recent_vol_sma = vol_sma.iloc[-45:].reset_index(drop=True)
        swing_highs, swing_lows = find_swings(recent, SWING_LOOKBACK)

        bar = recent.iloc[-1]
        op = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        price = float(bar["close"])
        candle_time = d15["timestamp"].iloc[-1]

        last_vol_avg = float(recent_vol_sma.iloc[-1])
        vol_ratio = float(bar["volume"]) / max(last_vol_avg, 1e-9) if np.isfinite(last_vol_avg) else float("nan")

        common = {
            "symbol": symbol,
            "entry": price,
            "entry_price": price,
            "atr": atr_15,
            # فیکس ۱: قبلاً به اشتباه adx_1h نام داشت؛ این نسبت حجم کندل جاری به میانگین ۲۰ کندل قبل است
            "vol_ratio": round(vol_ratio, 2) if np.isfinite(vol_ratio) else None,
            "structure_1h": "ICT_OTE_FVG_VOL",
            # فیکس ۲: بایاس از ۱H می‌آید، نه ۴H
            "trend_1h": "BULLISH" if bias_long else "BEARISH",
            "candle_time": candle_time.isoformat(),
            "strategy_version": STRATEGY_VERSION,
            "risk_reward": RR_RATIO,
        }

        # 3. Bullish ICT MSS + Volume + Fibo OTE (0.618 - 0.786) + Mandatory FVG
        if bias_long and len(swing_highs) >= 1 and len(swing_lows) >= 1:
            for sh_idx, sh_val in reversed(swing_highs):
                if sh_idx >= len(recent) - 3:
                    continue
                prior_lows = [l for l in swing_lows if l[0] < sh_idx]
                if not prior_lows:
                    continue
                sl_idx, sl_val = prior_lows[-1]

                mss_idx = None
                for k in range(sh_idx + 1, len(recent) - 1):
                    v_avg = float(recent_vol_sma.iloc[k])
                    if recent["close"].iloc[k] > sh_val and np.isfinite(v_avg) and recent["volume"].iloc[k] >= v_avg * VOL_MULTIPLIER:
                        mss_idx = k
                        break

                if mss_idx is None:
                    continue

                leg_high = float(recent["high"].iloc[mss_idx:].max())
                impulse_range = leg_high - sl_val
                if impulse_range < MIN_IMPULSE_ATR * atr_15:
                    continue

                fibo_618 = leg_high - FIBO_MIN * impulse_range
                fibo_786 = leg_high - FIBO_MAX * impulse_range

                if low <= fibo_618 and price >= fibo_786 and price > op:
                    if not has_fvg_in_zone(recent, sl_idx, mss_idx + 1, "LONG", fibo_786, fibo_618):
                        continue
                    sl_cand = sl_val - STOP_BUFFER_ATR * atr_15
                    risk_cand = price - sl_cand
                    if MIN_STOP_ATR * atr_15 <= risk_cand <= MAX_STOP_ATR * atr_15:
                        cost = price * ROUND_TRIP_COST_PCT
                        reward = RR_RATIO * (risk_cand + cost) + cost
                        target = price + reward
                        return {
                            **common,
                            "signal": "LONG",
                            "side": "LONG",
                            "code": "SIGNAL_LONG",
                            "structure_1h": "ICT_FIBO_OTE+FVG",
                            "stop": sl_cand,
                            "stop_loss": sl_cand,
                            "target": target,
                            "take_profit": target,
                            "risk_dist": risk_cand,
                            "cost_pct": ROUND_TRIP_COST_PCT,
                            # فیکس ۴: zone_id فقط از سوینگ‌های ثابت ساخته می‌شود (نه leg_high که با رشد لگ عوض می‌شود)
                            "zone_id": f"LONG:OTE:{round(sl_val, 4)}:{round(sh_val, 4)}",
                            "confidence": 88,
                            "reason": "شکست ساختار صعودی با حجم بالا + FVG داخل ناحیه فیبو OTE (0.618-0.786)",
                        }

        # 4. Bearish ICT MSS + Volume + Fibo OTE (0.618 - 0.786) + Mandatory FVG
        if bias_short and len(swing_highs) >= 1 and len(swing_lows) >= 1:
            for sl_idx, sl_val in reversed(swing_lows):
                if sl_idx >= len(recent) - 3:
                    continue
                prior_highs = [h for h in swing_highs if h[0] < sl_idx]
                if not prior_highs:
                    continue
                sh_idx, sh_val = prior_highs[-1]

                mss_idx = None
                for k in range(sl_idx + 1, len(recent) - 1):
                    v_avg = float(recent_vol_sma.iloc[k])
                    if recent["close"].iloc[k] < sl_val and np.isfinite(v_avg) and recent["volume"].iloc[k] >= v_avg * VOL_MULTIPLIER:
                        mss_idx = k
                        break

                if mss_idx is None:
                    continue

                leg_low = float(recent["low"].iloc[mss_idx:].min())
                impulse_range = sh_val - leg_low
                if impulse_range < MIN_IMPULSE_ATR * atr_15:
                    continue

                fibo_618 = leg_low + FIBO_MIN * impulse_range
                fibo_786 = leg_low + FIBO_MAX * impulse_range

                if high >= fibo_618 and price <= fibo_786 and price < op:
                    if not has_fvg_in_zone(recent, sh_idx, mss_idx + 1, "SHORT", fibo_618, fibo_786):
                        continue
                    sl_cand = sh_val + STOP_BUFFER_ATR * atr_15
                    risk_cand = sl_cand - price
                    if MIN_STOP_ATR * atr_15 <= risk_cand <= MAX_STOP_ATR * atr_15:
                        cost = price * ROUND_TRIP_COST_PCT
                        reward = RR_RATIO * (risk_cand + cost) + cost
                        target = price - reward
                        return {
                            **common,
                            "signal": "SHORT",
                            "side": "SHORT",
                            "code": "SIGNAL_SHORT",
                            "structure_1h": "ICT_FIBO_OTE+FVG",
                            "stop": sl_cand,
                            "stop_loss": sl_cand,
                            "target": target,
                            "take_profit": target,
                            "risk_dist": risk_cand,
                            "cost_pct": ROUND_TRIP_COST_PCT,
                            # فیکس ۴
                            "zone_id": f"SHORT:OTE:{round(sh_val, 4)}:{round(sl_val, 4)}",
                            "confidence": 88,
                            "reason": "شکست ساختار نزولی با حجم بالا + FVG داخل ناحیه فیبو OTE (0.618-0.786)",
                        }

        return hold("HOLD_WAITING_OTE", "در انتظار شکست ساختار با حجم و FVG داخل فیبو OTE", **common)

    except Exception as exc:
        logger.exception("analyze_market failed for %s", symbol)
        return hold("HOLD_RUNTIME_ERROR", f"خطای داخلی تحلیل: {exc}", symbol=symbol)


def generate_signal(df_15m, df_1h, df_4h=None, symbol=None, now=None, only_closed=True,
                    max_stale_candles=DEFAULT_MAX_STALE_CANDLES):
    return analyze_market(df_15m, df_1h, df_4h, symbol, now=now, only_closed=only_closed,
                          max_stale_candles=max_stale_candles)


class SignalGuard:
    """
    فیکس ۳: ثبت وضعیت از چک جدا شد.

    استفاده:
        if guard.check(result):
            ok = send_to_telegram(result)
            if ok:
                guard.commit(result)   # فقط بعد از ارسال موفق
    """

    def __init__(self, cooldown_minutes: int = 90, path: str = None):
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
        """فقط بررسی می‌کند؛ هیچ چیزی ذخیره نمی‌کند."""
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
        """بعد از ارسال موفق سیگنال صدا زده شود."""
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
            os.replace(tmp, self.path)  # ذخیره اتمیک
        except Exception:
            logger.exception("could not save guard state")
