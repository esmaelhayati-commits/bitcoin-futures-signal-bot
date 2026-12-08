import os
import json
import time
import ccxt
import pandas as pd
import requests
from strategy import analyze_fibo_strategy, LEVERAGE, MIN_CANDLES
from chart import generate_signal_chart

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

GUARD_FILE = "signal_guard_state.json"
DEMO_FILE = "live_trader_state.json"

INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.02   # ریسک 2% در هر معامله (هماهنگ با بک‌تست سودده)
MAX_OPEN_POSITIONS = 3      # حداکثر ۳ پوزیشن هم‌زمان برای مدیریت مارجین
FEE_RATE = 0.0006           # کارمزد صرافی
COOLDOWN_SECONDS = 3600     # جلوگیری از ورود تکراری روی یک ارز تا ۱ ساعت
TIMEFRAME = "5m"

def load_json(filepath, default_data):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                if isinstance(data, dict) and data:
                    return data
        except Exception:
            pass
    return default_data

def save_json(filepath, data):
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

def send_telegram_message(text, chart_path=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[TELEGRAM MSG]\n{text}\n", flush=True)
        return

    try:
        if chart_path and os.path.exists(chart_path):
            url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendPhoto"
            with open(chart_path, "rb") as photo:
                requests.post(
                    url,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": text, "parse_mode": "Markdown"},
                    files={"photo": photo},
                    timeout=15
                )
        else:
            url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
            requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
                timeout=15
            )
    except Exception as e:
        print(f"Telegram Error: {e}", flush=True)

def update_open_demo_positions(exchange, demo_state):
    """بررسی وضعیت پوزیشن‌های دمو باز و بستن خودکار در TP1، TP2، SL یا لیکوئید"""
    open_positions = demo_state.get("open_positions", [])
    if not open_positions:
        return demo_state

    remaining_positions = []
    for pos in open_positions:
        symbol = pos["symbol"]
        clean_name = symbol.replace('/USDT:USDT', '').replace(':USDT', '')
        try:
            # دریافت آخرین کندل‌ها برای بررسی دقیق برخورد قیمت با تارگت یا استاپ
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=3)
            if not ohlcv:
                remaining_positions.append(pos)
                continue

            recent_high = max(c[2] for c in ohlcv[-2:])
            recent_low = min(c[3] for c in ohlcv[-2:])
            current_price = ohlcv[-1][4]

            side = pos["side"]
            entry = pos["entry"]
            sl = pos["sl"]
            tp1 = pos["tp1"]
            tp2 = pos["tp2"]
            liq = pos["liq"]
            margin = pos["margin"]

            exit_price = None
            reason = None

            if side == "LONG":
                if recent_low <= liq:
                    exit_price, reason = liq, "LIQUIDATED 💀"
                elif recent_low <= sl:
                    exit_price, reason = sl, "STOP LOSS 🛑"
                elif recent_high >= tp2:
                    exit_price, reason = tp2, "TAKE PROFIT 2 🎯🎯"
                elif recent_high >= tp1 and not pos.get("tp1_hit", False):
                    half_notional = margin * LEVERAGE * 0.5
                    pnl_half = ((tp1 - entry) / entry) * half_notional - (half_notional * FEE_RATE)
                    demo_state["balance"] = round(demo_state["balance"] + pnl_half, 4)
                    pos["margin"] = round(margin * 0.5, 4)
                    pos["sl"] = entry
                    pos["tp1_hit"] = True
                    msg = (
                        f"✅ **تارگت اول (TP1) پوزیشن دمو تاچ شد!**\n"
                        f"💎 ارز: `{clean_name}/USDT` (LONG 25x)\n"
                        f"💰 سود سیو شده (نصف حجم): `${pnl_half:+.2f}`\n"
                        f"🛡 حد ضرر بقیه پوزیشن به نقطه ورود (`{entry}`) منتقل شد (ریسک‌فری).\n"
                        f"💵 موجودی جدید دمو: `${demo_state['balance']:.2f}`"
                    )
                    send_telegram_message(msg)

            elif side == "SHORT":
                if recent_high >= liq:
                    exit_price, reason = liq, "LIQUIDATED 💀"
                elif recent_high >= sl:
                    exit_price, reason = sl, "STOP LOSS 🛑"
                elif recent_low <= tp2:
                    exit_price, reason = tp2, "TAKE PROFIT 2 🎯🎯"
                elif recent_low <= tp1 and not pos.get("tp1_hit", False):
                    half_notional = margin * LEVERAGE * 0.5
                    pnl_half = ((entry - tp1) / entry) * half_notional - (half_notional * FEE_RATE)
                    demo_state["balance"] = round(demo_state["balance"] + pnl_half, 4)
                    pos["margin"] = round(margin * 0.5, 4)
                    pos["sl"] = entry
                    pos["tp1_hit"] = True
                    msg = (
                        f"✅ **تارگت اول (TP1) پوزیشن دمو تاچ شد!**\n"
                        f"💎 ارز: `{clean_name}/USDT` (SHORT 25x)\n"
                        f"💰 سود سیو شده (نصف حجم): `${pnl_half:+.2f}`\n"
                        f"🛡 حد ضرر بقیه پوزیشن به نقطه ورود (`{entry}`) منتقل شد (ریسک‌فری).\n"
                        f"💵 موجودی جدید دمو: `${demo_state['balance']:.2f}`"
                    )
                    send_telegram_message(msg)

            if exit_price is not None:
                rem_notional = pos["margin"] * LEVERAGE
                if "LIQUIDATED" in reason:
                    pnl = -pos["margin"]
                    demo_state["losses"] += 1
                else:
                    raw_pnl = ((exit_price - entry) / entry) * rem_notional if side == "LONG" else ((entry - exit_price) / entry) * rem_notional
                    pnl = raw_pnl - (rem_notional * FEE_RATE)
                    if pnl > 0 or pos.get("tp1_hit", False):
                        demo_state["wins"] += 1
                    else:
                        demo_state["losses"] += 1

                demo_state["balance"] = round(demo_state["balance"] + pnl, 4)
                demo_state["total_trades"] += 1

                total_pnl = demo_state["balance"] - INITIAL_BALANCE
                win_rate = (demo_state["wins"] / demo_state["total_trades"] * 100) if demo_state["total_trades"] > 0 else 0

                close_msg = (
                    f"🔔 **بسته شدن پوزیشن دمو ({reason})**\n\n"
                    f"💎 **ارز:** `{clean_name}/USDT` ({side} 25x)\n"
                    f"📍 **ورود:** `{entry}` | **خروج:** `{exit_price}`\n"
                    f"💵 **سود/ضرر این بخش:** `${pnl:+.2f}`\n"
                    f"━━━━━━━━━━━━━━━\n"
                    f"🏦 **موجودی کل دمو:** `${demo_state['balance']:.2f}` (`{total_pnl:+.2f}$`)\n"
                    f"📊 **آمار کل:** {demo_state['total_trades']} ترید | برد: {demo_state['wins']} | باخت: {demo_state['losses']} (وین‌ریت: {win_rate:.1f}%)"
                )
                send_telegram_message(close_msg)
            else:
                remaining_positions.append(pos)

            time.sleep(0.1)
        except Exception as e:
            print(f"Error updating position {symbol}: {e}", flush=True)
            remaining_positions.append(pos)

    demo_state["open_positions"] = remaining_positions
    return demo_state

def run_bot():
    print("شروع اجرای ربات تریدر دمو روی صرافی XT...", flush=True)
    exchange = ccxt.xt({
        'enableRateLimit': True,
        'options': {'defaultType': 'swap'}
    })

    guard_state = load_json(GUARD_FILE, {})
    demo_state = load_json(DEMO_FILE, {
        "initial_balance": INITIAL_BALANCE,
        "balance": INITIAL_BALANCE,
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "open_positions": []
    })

    # 1. ابتدا بررسی و مدیریت پوزیشن‌های باز دمو
    demo_state = update_open_demo_positions(exchange, demo_state)

    if demo_state["balance"] <= 5.0:
        print("موجودی دمو به زیر ۵ دلار رسید. توقف باز کردن پوزیشن جدید.", flush=True)
        save_json(DEMO_FILE, demo_state)
        return

    # 2. بررسی ظرفیت پوزیشن هم‌زمان
    if len(demo_state["open_positions"]) >= MAX_OPEN_POSITIONS:
        print(f"حداکثر تعداد پوزیشن هم‌زمان ({MAX_OPEN_POSITIONS}) باز است. انتظار برای بسته شدن پوزیشن‌ها...", flush=True)
        save_json(DEMO_FILE, demo_state)
        return

    # 3. اسکن ارزهای پرحجم فیوچرز XT برای یافتن موقعیت جدید
    markets = exchange.load_markets()
    tickers = exchange.fetch_tickers()

    # فیلتر ارزهای USDT-M با حجم معاملات 24 ساعته بالای 2 میلیون دلار (برای سرعت بالا و جلوگیری از اسلیپیج)
    active_symbols = []
    for sym, m in markets.items():
        if m.get('swap') and m.get('quote') == 'USDT' and m.get('active'):
            quote_vol = tickers.get(sym, {}).get('quoteVolume', 0) or 0
            if quote_vol >= 2_000_000:
                active_symbols.append(sym)

    print(f"اسکن {len(active_symbols)} ارز پرحجم فیوچرز XT...", flush=True)
    current_time = int(time.time())
    open_symbols = {p["symbol"] for p in demo_state["open_positions"]}

    for symbol in active_symbols:
        if len(demo_state["open_positions"]) >= MAX_OPEN_POSITIONS:
            break
        if symbol in open_symbols:
            continue
        if current_time - guard_state.get(symbol, 0) < COOLDOWN_SECONDS:
            continue

        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=230)
            if not ohlcv or len(ohlcv) < MIN_CANDLES:
                continue

