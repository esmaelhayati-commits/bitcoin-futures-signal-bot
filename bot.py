
import os
import json
import time
import tempfile
import ccxt
import pandas as pd
import requests

from strategy import analyze_fibo_strategy, LEVERAGE, MIN_CANDLES
from chart import generate_signal_chart


# =========================
# TELEGRAM
# =========================

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

TG_BASE = "https://api.telegram.org/bot"

# =========================
# FILES
# =========================

GUARD_FILE = "signal_guard_state.json"
DEMO_FILE = "live_trader_state.json"

# =========================
# DEMO SETTINGS
# =========================

INITIAL_BALANCE = 200.0

FIXED_MARGIN = 3.0
MAX_OPEN_POSITIONS = 3
MAX_PER_SIDE = 3

FEE_RATE = 0.0006
COOLDOWN_SECONDS = 3600
HEARTBEAT_SECONDS = 3600

TIMEFRAME = "15m"
HTF_TIMEFRAME = "1h"

ALLOWED_SIDES = ["LONG"]

# فقط این نمادها اسکن می‌شوند.
WHITELIST_SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "XRP/USDT:USDT",
    "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT", "LINK/USDT:USDT",
    "SUI/USDT:USDT", "NEAR/USDT:USDT", "BNB/USDT:USDT", "TON/USDT:USDT",
    "DOT/USDT:USDT", "TRX/USDT:USDT", "BCH/USDT:USDT", "LTC/USDT:USDT",
    "UNI/USDT:USDT", "APT/USDT:USDT", "ATOM/USDT:USDT", "ETC/USDT:USDT",
    "FIL/USDT:USDT", "ARB/USDT:USDT", "OP/USDT:USDT", "INJ/USDT:USDT",
    "TIA/USDT:USDT", "SEI/USDT:USDT", "RENDER/USDT:USDT", "FET/USDT:USDT",
    "AAVE/USDT:USDT", "PEPE/USDT:USDT"
]

TF_MS = 15 * 60 * 1000


# =========================
# JSON STORAGE
# =========================

def load_json(filepath, default_data):
    result = dict(default_data)

    if not os.path.exists(filepath):
        return result

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            result.update(data)

    except Exception as e:
        print(f"JSON load error ({filepath}): {e}", flush=True)

    return result


def save_json(filepath, data):
    """
    ذخیره اتمیک:
    ابتدا فایل موقت نوشته می‌شود و سپس جایگزین فایل اصلی می‌شود.
    """

    directory = os.path.dirname(os.path.abspath(filepath))

    fd, temp_path = tempfile.mkstemp(
        prefix=".tmp_",
        suffix=".json",
        dir=directory
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False
            )
            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, filepath)

    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def get_default_demo():
    return {
        "initial_balance": INITIAL_BALANCE,
        "balance": INITIAL_BALANCE,
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "open_positions": []
    }


def normalize_demo(demo):
    if not isinstance(demo.get("open_positions"), list):
        demo["open_positions"] = []

    for key, default in [
        ("initial_balance", INITIAL_BALANCE),
        ("balance", INITIAL_BALANCE),
        ("total_trades", 0),
        ("wins", 0),
        ("losses", 0),
    ]:
        if key not in demo:
            demo[key] = default

    return demo


def get_locked_margin(demo):
    return sum(
        float(p.get("margin", 0))
        for p in demo.get("open_positions", [])
    )


def get_free_balance(demo):
    locked = get_locked_margin(demo)
    return round(
        max(0.0, float(demo["balance"]) - locked),
        4
    )


# =========================
# TELEGRAM
# =========================

def send_tg(message, chart_path=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[TG]\n{message}\n", flush=True)
        return

    try:
        if chart_path and os.path.exists(chart_path):
            url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendPhoto"

            with open(chart_path, "rb") as photo:
                response = requests.post(
                    url,
                    data={
                        "chat_id": TELEGRAM_CHAT_ID,
                        "caption": message,
                        "parse_mode": "Markdown"
                    },
                    files={"photo": photo},
                    timeout=20
                )

            if response.status_code == 200:
                return

            print(
                f"Telegram photo error: {response.status_code} {response.text}",
                flush=True
            )

        url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendMessage"

        response = requests.post(
            url,
            data={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": message,
                "parse_mode": "Markdown"
            },
            timeout=20
        )

        if response.status_code != 200:
            print(
                f"Telegram message error: {response.status_code} {response.text}",
                flush=True
            )

    except Exception as e:
        print(f"Telegram error: {e}", flush=True)


# =========================
# POSITION HELPERS
# =========================

def valid_position(p):
    required = [
        "symbol", "side", "entry", "sl",
        "tp1", "tp2", "liq", "margin"
    ]

    if not all(k in p for k in required):
        return False

    try:
        values = [
            float(p["entry"]),
            float(p["sl"]),
            float(p["tp1"]),
            float(p["tp2"]),
            float(p["liq"]),
            float(p["margin"])
        ]

        if not all(pd.notna(v) for v in values):
            return False

        if any(v <= 0 for v in values):
            return False

        if p["side"] == "LONG":
            return (
                p["liq"] < p["sl"] < p["entry"]
                < p["tp1"] < p["tp2"]
            )

        if p["side"] == "SHORT":
            return (
                p["tp2"] < p["tp1"] < p["entry"]
                < p["sl"] < p["liq"]
            )

    except (TypeError, ValueError):
        return False

    return False


def calculate_close_pnl(position, exit_price):
    entry = float(position["entry"])
    margin = float(position["margin"])
    side = position["side"]

    notional = margin * LEVERAGE

    if side == "LONG":
        raw_pnl = ((exit_price - entry) / entry) * notional
    else:
        raw_pnl = ((entry - exit_price) / entry) * notional

    close_fee = notional * FEE_RATE
    net_pnl = raw_pnl - close_fee

    return net_pnl, close_fee


def calculate_tp1_pnl(position):
    entry = float(position["entry"])
    tp1 = float(position["tp1"])
    margin = float(position["margin"])

    half_notional = (margin * 0.5) * LEVERAGE

    if position["side"] == "LONG":
        raw_pnl = ((tp1 - entry) / entry) * half_notional
    else:
        raw_pnl = ((entry - tp1) / entry) * half_notional

    close_fee = half_notional * FEE_RATE

    return raw_pnl - close_fee, close_fee


def position_name(position):
    return (
        position["symbol"]
        .replace("/USDT:USDT", "")
        .replace(":USDT", "")
    )


# =========================
# CANDLE PROCESSING
# =========================

def get_closed_candles(exchange, symbol, position):
    """
    فقط کندل‌هایی را برمی‌گرداند که:
    1. بسته شده باشند.
    2. بعد از زمان ورود باشند.
    3. قبلاً پردازش نشده باشند.
    """

    last_checked = int(position.get("last_checked_ts", 0))
    opened_at_ms = int(position.get("opened_at_ms", 0))

    since_ms = max(last_checked, opened_at_ms)

    candles = exchange.fetch_ohlcv(
        symbol,
        timeframe=TIMEFRAME,
        since=since_ms if since_ms > 0 else None,
        limit=500
    )

    if not candles or len(candles) < 2:
        return []

    now_ms = int(time.time() * 1000)

    # کندل آخر ممکن است هنوز باز باشد.
    closed = candles[:-1]

    result = []

    for candle in closed:
        candle_ts = int(candle[0])

        if candle_ts <= since_ms:
            continue

        # اطمینان از بسته‌شدن کندل
        if candle_ts + TF_MS > now_ms:
            continue

        result.append(candle)

    return sorted(result, key=lambda x: x[0])


def process_position_candle(position, candle, demo):
    """
    پردازش یک کندل بسته‌شده.

    سیاست محافظه‌کارانه:
    - اگر قبل از TP1 حد ضرر و TP1 در یک کندل دیده شوند،
      حد ضرر اولویت دارد.
    - اگر TP1 و برگشت تا نقطه ورود در همان کندل رخ دهند،
      باقی‌مانده در نقطه ورود بسته می‌شود.
    - اگر TP1 و TP2 در یک کندل باشند، فقط TP1 ثبت می‌شود.
    """

    timestamp, open_price, high, low, close, volume = candle

    side = position["side"]
    entry = float(position["entry"])
    sl = float(position["sl"])
    tp1 = float(position["tp1"])
    tp2 = float(position["tp2"])
    liq = float(position["liq"])

    notifications = []
    exit_price = None
    exit_reason = None

    if side == "LONG":

        # قبل از TP1
        if not position.get("tp1_hit", False):

            if low <= liq:
                exit_price = liq
                exit_reason = "LIQUIDATED 💀"

            elif low <= sl:
                exit_price = sl
                exit_reason = "STOP LOSS 🛑"

            elif high >= tp1:
                pnl_h, fee_h = calculate_tp1_pnl(position)

                demo["balance"] = round(
                    demo["balance"] + pnl_h,
                    4
                )

                position["realized_pnl"] = round(
                    float(position.get("realized_pnl", 0)) + pnl_h,
                    6
                )

                position["margin"] = round(
                    float(position["margin"]) * 0.5,
                    4
                )

                position["sl"] = entry
                position["tp1_hit"] = True

                notifications.append(
                    f"✅ *TP1 تاچ شد (دمو)*\n"
                    f"💎 `{position_name(position)}/USDT` (LONG)\n"
                    f"💰 سود خالص نیمه اول: `${pnl_h:+.3f}`\n"
                    f"کارمزد خروج: `-${fee_h:.4f}`\n"
                    f"🛡 حد ضرر باقی‌مانده به نقطه ورود منتقل شد.\n"
                    f"🏦 موجودی: `${demo['balance']:.2f}`"
                )

                # اگر کف همین کندل تا نقطه ورود برگشته باشد،
                # باقی‌مانده در نقطه ورود بسته می‌شود.
                if low <= entry:
                    exit_price = entry
                    exit_reason = "BREAKEVEN AFTER TP1"

                # TP2 در همین کندل ثبت نمی‌شود؛ ترتیب حرکت قیمت معلوم نیست.

        # بعد از TP1
        else:
            if low <= entry:
                exit_price = entry
                exit_reason = "BREAKEVEN STOP"

            elif high >= tp2:
                exit_price = tp2
                exit_reason = "TAKE PROFIT 2 🎯🎯"

    elif side == "SHORT":

        if not position.get("tp1_hit", False):

            if high >= liq:
                exit_price = liq
                exit_reason = "LIQUIDATED 💀"

            elif high >= sl:
                exit_price = sl
                exit_reason = "STOP LOSS 🛑"

            elif low <= tp1:
                pnl_h, fee_h = calculate_tp1_pnl(position)

                demo["balance"] = round(
                    demo["balance"] + pnl_h,
                    4
                )

                position["realized_pnl"] = round(
                    float(position.get("realized_pnl", 0)) + pnl_h,
                    6
                )

                position["margin"] = round(
                    float(position["margin"]) * 0.5,
                    4
                )

                position["sl"] = entry
                position["tp1_hit"] = True

                notifications.append(
                    f"✅ *TP1 تاچ شد (دمو)*\n"
                    f"💎 `{position_name(position)}/USDT` (SHORT)\n"
                    f"💰 سود خالص نیمه اول: `${pnl_h:+.3f}`\n"
                    f"کارمزد خروج: `-${fee_h:.4f}`\n"
                    f"🛡 حد ضرر باقی‌مانده به نقطه ورود منتقل شد.\n"
                    f"🏦 موجودی: `${demo['balance']:.2f}`"
                )

                if high >= entry:
                    exit_price = entry
                    exit_reason = "BREAKEVEN AFTER TP1"

        else:
            if high >= entry:
                exit_price = entry
                exit_reason = "BREAKEVEN STOP"

            elif low <= tp2:
                exit_price = tp2
                exit_reason = "TAKE PROFIT 2 🎯🎯"

    position["last_checked_ts"] = int(timestamp)

    if exit_price is None:
        return False, notifications

    if "LIQUIDATED" in exit_reason:
        remaining_pnl = -float(position["margin"])
        close_fee = 0.0
    else:
        remaining_pnl, close_fee = calculate_close_pnl(
            position,
            exit_price
        )

    demo["balance"] = round(
        demo["balance"] + remaining_pnl,
        4
    )

    total_net_pnl = (
        float(position.get("realized_pnl", 0))
        + remaining_pnl
        - float(position.get("open_fee", 0))
    )

    demo["total_trades"] = demo.get("total_trades", 0) + 1

    if total_net_pnl > 0:
        demo["wins"] = demo.get("wins", 0) + 1
    else:
        demo["losses"] = demo.get("losses", 0) + 1

    total_pnl = demo["balance"] - demo.get(
        "initial_balance",
        INITIAL_BALANCE
    )

    win_rate = (
        demo["wins"] / demo["total_trades"] * 100
        if demo["total_trades"] > 0
        else 0
    )

    notifications.append(
        f"🔔 *پوزیشن دمو بسته شد ({exit_reason})*\n"
        f"💎 `{position_name(position)}/USDT` ({side})\n"
        f"📍 ورود: `{entry}` | خروج: `{exit_price}`\n"
        f"💵 سود/ضرر خالص این خروج: `${remaining_pnl:+.3f}`\n"
        f"💰 سود/ضرر کل معامله با احتساب TP1 و کارمزد ورود: "
        f"`${total_net_pnl:+.3f}`\n"
        f"کارمزد خروج: `-${close_fee:.4f}`\n"
        f"🏦 موجودی: `${demo['balance']:.2f}` "
        f"(`{total_pnl:+.2f}$` نسبت به شروع)\n"
        f"📊 معاملات: {demo['total_trades']} | "
        f"وین‌ریت: {win_rate:.1f}%"
    )

    return True, notifications


# =========================
# UPDATE OPEN POSITIONS
# =========================

def update_demo_positions(exchange, demo):
    open_positions = demo.get("open_positions", [])

    remaining = []
    notifications = []

    for position in open_positions:

        if not valid_position(position):
            print(
                f"Invalid saved position skipped: {position.get('symbol')}",
                flush=True
            )
            remaining.append(position)
            continue

        symbol = position["symbol"]

        try:
            candles = get_closed_candles(
                exchange,
                symbol,
                position
            )

            closed_position = False

            for candle in candles:
                closed_position, new_notifications = process_position_candle(
                    position,
                    candle,
                    demo
                )

                notifications.extend(new_notifications)

                if closed_position:
                    break

            if not closed_position:
                remaining.append(position)

            time.sleep(0.15)

        except Exception as e:
            print(
                f"Error updating position {symbol}: {e}",
                flush=True
            )
            remaining.append(position)

    demo["open_positions"] = remaining

    return demo, notifications


# =========================
# SIGNAL DATA
# =========================

def make_dataframe(ohlcv):
    return pd.DataFrame(
        ohlcv,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume"
        ]
    )


def valid_signal(signal):
    if not isinstance(signal, dict):
        return False

    required = [
        "side", "entry", "sl",
        "tp1", "tp2", "liq"
    ]

    if not all(k in signal for k in required):
        return False

    if signal["side"] not in ALLOWED_SIDES:
        return False

    try:
        entry = float(signal["entry"])
        sl = float(signal["sl"])
        tp1 = float(signal["tp1"])
        tp2 = float(signal["tp2"])
        liq = float(signal["liq"])

        values = [entry, sl, tp1, tp2, liq]

        if not all(pd.notna(v) for v in values):
            return False

        if not (0 < liq < sl < entry < tp1 < tp2):
            return False

    except (ValueError, TypeError):
        return False

    return True


# =========================
# OPEN DEMO POSITION
# =========================

def open_demo_position(demo, symbol, signal):
    if not valid_signal(signal):
        return False, "Invalid signal"

    if len(demo["open_positions"]) >= MAX_OPEN_POSITIONS:
        return False, "Maximum open positions reached"

    if any(p.get("symbol") == symbol for p in demo["open_positions"]):
        return False, "Symbol already open"

    same_side_count = sum(
        1 for p in demo["open_positions"]
        if p.get("side") == signal["side"]
    )

    if same_side_count >= MAX_PER_SIDE:
        return False, "Maximum same-side positions reached"

    current_free = get_free_balance(demo)
    notional = FIXED_MARGIN * LEVERAGE
    open_fee = notional * FEE_RATE

    if current_free < FIXED_MARGIN + open_fee:
        return False, "Insufficient free balance"

    now_ms = int(time.time() * 1000)
    now_sec = now_ms // 1000

    demo["balance"] = round(
        demo["balance"] - open_fee,
        4
    )

    position = {
        "symbol": symbol,
        "side": signal["side"],
        "strategy": signal.get("strategy", "BOS_RSI"),

        "entry": float(signal["entry"]),
        "sl": float(signal["sl"]),
        "tp1": float(signal["tp1"]),
        "tp2": float(signal["tp2"]),
        "liq": float(signal["liq"]),

        "margin": FIXED_MARGIN,
        "leverage": LEVERAGE,
        "notional": notional,

        "open_fee": round(open_fee, 6),
        "realized_pnl": 0.0,

        "tp1_hit": False,

        "opened_at": now_sec,
        "opened_at_ms": now_ms,

        # کندل شامل زمان ورود پردازش نمی‌شود.
        "last_checked_ts": now_ms
    }

    demo["open_positions"].append(position)

    return True, position


# =========================
# MAIN BOT
# =========================

def run_bot():
    print(
        f"START XT PAPER DEMO BOT | "
        f"{TIMEFRAME}/{HTF_TIMEFRAME} | "
        f"{LEVERAGE}x | "
        f"Margin ${FIXED_MARGIN} | "
        f"Balance ${INITIAL_BALANCE}",
        flush=True
    )

    # این اتصال فقط برای دریافت اطلاعات بازار است.
    # هیچ سفارش واقعی ارسال نمی‌شود.
    exchange = ccxt.xt({
        "enableRateLimit": True,
        "options": {
            "defaultType": "swap"
        }
    })

    guard = load_json(GUARD_FILE, {})

    demo = normalize_demo(
        load_json(DEMO_FILE, get_default_demo())
    )

    # ابتدا پوزیشن‌های قبلی مدیریت می‌شوند.
    demo, position_notifications = update_demo_positions(
        exchange,
        demo
    )

    # وضعیت بعد از مدیریت پوزیشن‌ها ذخیره شود.
    save_json(DEMO_FILE, demo)

    for message in position_notifications:
        send_tg(message)

    signals_found = 0
    now = int(time.time())

    free_balance = get_free_balance(demo)

    if (
        free_balance >= FIXED_MARGIN
        and len(demo["open_positions"]) < MAX_OPEN_POSITIONS
    ):
        markets = exchange.load_markets()

        symbols = [
            symbol
            for symbol in WHITELIST_SYMBOLS
            if (
                symbol in markets
                and markets[symbol].get("active")
            )
        ]

        print(
            f"Scanning {len(symbols)} symbols "
            f"on {TIMEFRAME}/{HTF_TIMEFRAME}",
            flush=True
        )

        open_symbols = {
            p["symbol"]
            for p in demo["open_positions"]
        }

        for symbol in symbols:

            if len(demo["open_positions"]) >= MAX_OPEN_POSITIONS:
                break

            if symbol in open_symbols:
                continue

            last_signal_time = int(guard.get(symbol, 0))

            if now - last_signal_time < COOLDOWN_SECONDS:
                continue

            try:
                ohlcv_ltf = exchange.fetch_ohlcv(
                    symbol,
                    timeframe=TIMEFRAME,
                    limit=230
                )

                if not ohlcv_ltf or len(ohlcv_ltf) < MIN_CANDLES:
                    continue

                ohlcv_htf = exchange.fetch_ohlcv(
                    symbol,
                    timeframe=HTF_TIMEFRAME,
                    limit=70
                )

                if not ohlcv_htf or len(ohlcv_htf) < 55:
                    continue

                df_ltf = make_dataframe(ohlcv_ltf)
                df_htf = make_dataframe(ohlcv_htf)

                signal = analyze_fibo_strategy(
                    df_ltf,
                    df_htf
                )

                if not valid_signal(signal):
                    continue

                opened, result = open_demo_position(
                    demo,
                    symbol,
                    signal
                )

                if not opened:
                    continue

                guard[symbol] = int(time.time())
                signals_found += 1
                open_symbols.add(symbol)

                name = (
                    symbol
                    .replace("/USDT:USDT", "")
                    .replace(":USDT", "")
                )

                free_after = get_free_balance(demo)

                message = (
                    f"🟢 *ورود پوزیشن دمو BOS_RSI*\n"
                    f"💎 `{name}/USDT` (LONG)\n"
                    f"⏱ تایم‌فریم: {TIMEFRAME}/{HTF_TIMEFRAME}\n"
                    f"⚙️ اهرم: `{LEVERAGE}x`\n"
                    f"💵 مارجین: `${FIXED_MARGIN:.2f}`\n"
                    f"کارمزد ورود: `-${result['open_fee']:.4f}`\n"
                    f"🏦 موجودی: `${demo['balance']:.2f}`\n"
                    f"💳 مانده آزاد: `${free_after:.2f}`\n"
                    f"🎯 ورود: `{result['entry']}`\n"
                    f"✅ TP1: `{result['tp1']}`\n"
                    f"🎯 TP2: `{result['tp2']}`\n"
                    f"🛑 SL: `{result['sl']}`\n"
                    f"⚠️ لیکوئید تقریبی: `{result['liq']}`\n"
                    f"📊 پوزیشن‌های باز: "
                    f"{len(demo['open_positions'])}/{MAX_OPEN_POSITIONS}"
                )

                chart_file = f"chart_{name}.png"

                try:
                    generate_signal_chart(
                        df_ltf,
                        symbol,
                        signal,
                        chart_file
                    )
                except Exception as chart_error:
                    print(
                        f"Chart error for {symbol}: {chart_error}",
                        flush=True
                    )
                    chart_file = None

                # قبل از ارسال پیام، وضعیت ذخیره شود.
                save_json(DEMO_FILE, demo)
                save_json(GUARD_FILE, guard)

                send_tg(
                    message,
                    chart_path=chart_file
                )

                if chart_file and os.path.exists(chart_file):
                    try:
                        os.remove(chart_file)
                    except OSError:
                        pass

                time.sleep(0.2)

            except Exception as e:
                print(
                    f"Error scanning {symbol}: {e}",
                    flush=True
                )

    # ذخیره نهایی
    save_json(DEMO_FILE, demo)

    if signals_found == 0 and (
        now - int(guard.get("_last_heartbeat", 0))
        >= HEARTBEAT_SECONDS
    ):
        guard["_last_heartbeat"] = now

        free_balance = get_free_balance(demo)

        send_tg(
            f"💓 *گزارش وضعیت ربات دمو*\n"
            f"📈 استراتژی: BOS_RSI\n"
            f"⏱ تایم‌فریم: {TIMEFRAME}/{HTF_TIMEFRAME}\n"
            f"⚙️ اهرم: `{LEVERAGE}x`\n"
            f"✅ اسکن انجام شد\n"
            f"📊 پوزیشن‌های باز: "
            f"{len(demo['open_positions'])}/{MAX_OPEN_POSITIONS}\n"
            f"🏦 موجودی کل: `${demo['balance']:.2f}`\n"
            f"💳 موجودی آزاد: `${free_balance:.2f}`\n"
            f"📉 تعداد معاملات بسته‌شده: "
            f"{demo['total_trades']}\n"
            f"🏆 برد: {demo['wins']} | باخت: {demo['losses']}"
        )

    save_json(GUARD_FILE, guard)
    save_json(DEMO_FILE, demo)

    print(
        f"DONE | Balance: {demo['balance']:.2f} | "
        f"Open positions: {len(demo['open_positions'])}",
        flush=True
    )


if __name__ == "__main__":
    run_bot()
