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

STATE_FILE = "signal_guard_state.json"
DEMO_FILE = "live_trader_state.json"

INITIAL_DEMO_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.02
FEE_RATE = 0.0006
MAX_OPEN_POSITIONS = 3
COOLDOWN_SECONDS = 3600
TIMEFRAME = "5m"

def load_json(filepath, default_data):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                if data:
                    return data
        except Exception:
            pass
    return default_data

def save_json(filepath, data):
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

def send_telegram_text(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DEMO LOG]\n{text}\n", flush=True)
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=15)
    except Exception as e:
        print(f"Telegram Text Error: {e}", flush=True)

def send_telegram_photo(caption, chart_path):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DEMO PHOTO LOG]\n{caption}\n", flush=True)
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(chart_path, "rb") as photo:
        try:
            requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption, "parse_mode": "Markdown"}, files={"photo": photo}, timeout=15)
        except Exception as e:
            print(f"Telegram Photo Error: {e}", flush=True)

def manage_open_demo_positions(exchange, demo_state):
    """بررسی پوزیشن‌های باز دمو و بستن خودکار روی تارگت‌ها یا حد ضرر"""
    open_positions = demo_state.get("open_positions", [])
    if not open_positions:
        return

    remaining_positions = []
    for pos in open_positions:
        symbol = pos["symbol"]
        clean_name = symbol.replace('/USDT:USDT', '').replace(':USDT', '')
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=5)
            if not ohlcv:
                remaining_positions.append(pos)
                continue

            recent_high = max(c[2] for c in ohlcv[-2:])
            recent_low = min(c[3] for c in ohlcv[-2:])
            curr_price = ohlcv[-1][4]

            side = pos["side"]
            entry = pos["entry"]
            sl = pos["sl"]
            tp1 = pos["tp1"]
            tp2 = pos["tp2"]
            liq = pos["liq"]
            margin = pos["margin"]
            notional = margin * LEVERAGE

            exit_price = None
            reason = None

            if side == "LONG":
                if recent_low <= liq:
                    exit_price, reason = liq, "لیکوئید (LIQ) 💀"
                elif recent_low <= sl:
                    exit_price, reason = sl, "حد ضرر (SL) 🛑" if not pos["tp1_hit"] else "نقطه ورود (ریسک‌فری) 🛡"
                elif recent_high >= tp2:
                    exit_price, reason = tp2, "تارگت دوم (TP2) 🎯✅"
                elif recent_high >= tp1 and not pos["tp1_hit"]:
                    half_n = notional * 0.5
                    pnl_half = ((tp1 - entry) / entry) * half_n - (half_n * FEE_RATE)
                    demo_state["balance"] = round(demo_state["balance"] + pnl_half, 2)
                    pos["margin"] = round(margin * 0.5, 4)
                    pos["sl"] = entry
                    pos["tp1_hit"] = True
                    send_telegram_text(
                        f"💰 **سیو سود تارگت اول (TP1) - حساب دمو**\n\n"
                        f"💎 **ارز:** `{clean_name}/USDT` ({side})\n"
                        f"✅ **سود ذخیره شده:** `+{pnl_half:.2f}$`\n"
                        f"🛡 **وضعیت:** نصف پوزیشن بسته شد و حد ضرر به نقطه ورود (`{entry}`) منتقل شد.\n"
                        f"💵 **موجودی فعلی دمو:** `{demo_state['balance']:.2f}$`"
                    )

            elif side == "SHORT":
                if recent_high >= liq:
                    exit_price, reason = liq, "لیکوئید (LIQ) 💀"
                elif recent_high >= sl:
                    exit_price, reason = sl, "حد ضرر (SL) 🛑" if not pos["tp1_hit"] else "نقطه ورود (ریسک‌فری) 🛡"
                elif recent_low <= tp2:
                    exit_price, reason = tp2, "تارگت دوم (TP2) 🎯✅"
                elif recent_low <= tp1 and not pos["tp1_hit"]:
                    half_n = notional * 0.5
                    pnl_half = ((entry - tp1) / entry) * half_n - (half_n * FEE_RATE)
                    demo_state["balance"] = round(demo_state["balance"] + pnl_half, 2)
                    pos["margin"] = round(margin * 0.5, 4)
                    pos["sl"] = entry
                    pos["tp1_hit"] = True
                    send_telegram_text(
                        f"💰 **سیو سود تارگت اول (TP1) - حساب دمو**\n\n"
                        f"💎 **ارز:** `{clean_name}/USDT` ({side})\n"
                        f"✅ **سود ذخیره شده:** `+{pnl_half:.2f}$`\n"
                        f"🛡 **وضعیت:** نصف پوزیشن بسته شد و حد ضرر به نقطه ورود (`{entry}`) منتقل شد.\n"
                        f"💵 **موجودی فعلی دمو:** `{demo_state['balance']:.2f}$`"
                    )

            if exit_price is not None:
                rem_n = pos["margin"] * LEVERAGE
                if "لیکوئید" in reason:
                    pnl = -pos["margin"]
                else:
                    raw_pnl = ((exit_price - entry) / entry) * rem_n if side == "LONG" else ((entry - exit_price) / entry) * rem_n
                    pnl = raw_pnl - (rem_n * FEE_RATE)

                demo_state["balance"] = round(demo_state["balance"] + pnl, 2)
                demo_state["total_trades"] += 1
                if pnl > 0 or pos["tp1_hit"]:
                    demo_state["wins"] += 1
                else:
                    demo_state["losses"] += 1

                win_rate = (demo_state["wins"] / demo_state["total_trades"]) * 100
                send_telegram_text(
                    f"🔔 **بسته شدن پوزیشن دمو**\n\n"
                    f"💎 **ارز:** `{clean_name}/USDT` ({side})\n"
                    f"📌 **علت بسته شدن:** {reason}\n"
                    f"💵 **سود/ضرر این بخش:** `{pnl:+.2f}$`\n"
                    f"🏦 **موجودی کل دمو:** `{demo_state['balance']:.2f}$` (شروع: 100$)\n"
                    f"📊 **آمار کل:** {demo_state['wins']} برد / {demo_state['losses']} باخت (وین‌ریت: {win_rate:.1f}%)"
                )
            else:
                remaining_positions.append(pos)

            time.sleep(0.1)
        except Exception as e:
            remaining_positions.append(pos)

    demo_state["open_positions"] = remaining_positions

def run_scanner():
    print("Connecting to XT Futures...", flush=True)
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    markets = exchange.load_markets()

    default_demo = {
        "balance": INITIAL_DEMO_BALANCE,
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "open_positions": []
    }
    demo_state = load_json(DEMO_FILE, default_demo)
    guard_state = load_json(STATE_FILE, {})

    # 1. ابتدا بررسی پوزیشن‌های دمو باز فعلی
    manage_open_demo_positions(exchange, demo_state)

    # 2. اگر ظرفیت پوزیشن باز داریم، اسکن ارزهای پرحجم صرافی XT برای سیگنال جدید
    if len(demo_state["open_positions"]) < MAX_OPEN_POSITIONS and demo_state["balance"] > 10.0:
        tickers = exchange.fetch_tickers()
        # فیلتر ارزهای فیوچرز با حجم 24 ساعته بالای 3 میلیون دلار برای سرعت و نقدشوندگی بالا
        symbols = [
            sym for sym, m in markets.items()
            if m.get('swap') and m.get('quote') == 'USDT' and m.get('active')
            and tickers.get(sym, {}).get('quoteVolume', 0) and tickers[sym]['quoteVolume'] > 3_000_000
        ]

        print(f"Scanning {len(symbols)} high-volume XT futures symbols...", flush=True)
        current_time = int(time.time())
        open_symbols = {p["symbol"] for p in demo_state["open_positions"]}

        for symbol in symbols:
            if len(demo_state["open_positions"]) >= MAX_OPEN_POSITIONS:
                break
            if symbol in open_symbols or (current_time - guard_state.get(symbol, 0) < COOLDOWN_SECONDS):
                continue

            try:
                ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=230)
                if not ohlcv or len(ohlcv) < MIN_CANDLES:
                    continue

                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                signal = analyze_fibo_strategy(df)

                if signal:
                    sl_pct = abs(signal['sl'] - signal['entry']) / signal['entry']
                    if sl_pct > 0:
                        risk_amount = demo_state["balance"] * RISK_PER_TRADE_PCT
                        margin_used = round(min((risk_amount / sl_pct) / LEVERAGE, demo_state["balance"] * 0.30), 2)

                        new_pos = {
                            "symbol": symbol,
                            "side": signal['side'],
                            "entry": signal['entry'],
                            "sl": signal['sl'],
                            "tp1": signal['tp1'],
                            "tp2": signal['tp2'],
                            "liq": signal['liq'],
                            "margin": margin_used,
                            "tp1_hit": False,
                            "opened_at": current_time
                        }
                        demo_state["open_positions"].append(new_pos)
