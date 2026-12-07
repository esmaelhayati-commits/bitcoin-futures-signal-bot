import os
import json
import time
import ccxt
import pandas as pd
import requests
from strategy import analyze_fibo_strategy, LEVERAGE
from chart import generate_signal_chart

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

STATE_FILE = "live_trader_state.json"
COOLDOWN_SECONDS = 3600
TIMEFRAME = "5m"

# تنظیمات مدیریت سرمایه دمو
INITIAL_BALANCE = 100.0
MARGIN_PER_TRADE_PCT = 0.10  # ورود با 10% سرمایه در هر معامله (مثلاً 10 دلار)
MAX_OPEN_POSITIONS = 5       # حداکثر 5 معامله هم‌زمان
TAKER_FEE = 0.0006           # کارمزد تقریبی صرافی XT (0.06%)

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                data = json.load(f)
                if "balance" in data:
                    return data
        except Exception:
            pass
    return {
        "balance": INITIAL_BALANCE,
        "initial_balance": INITIAL_BALANCE,
        "open_positions": {},
        "closed_trades": [],
        "cooldowns": {}
    }

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def send_telegram_text(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DEMO LOG]\n{text}\n")
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "Markdown"
    }
    try:
        requests.post(url, data=payload, timeout=15)
    except Exception as e:
        print(f"Telegram Text Error: {e}")

def send_telegram_photo(caption, chart_path):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[DEMO PHOTO LOG]\n{caption}\n")
        return
    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(chart_path, "rb") as photo:
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "caption": caption,
            "parse_mode": "Markdown"
        }
        files = {"photo": photo}
        try:
            requests.post(url, data=payload, files=files, timeout=15)
        except Exception as e:
            print(f"Telegram Photo Error: {e}")

def check_open_positions(exchange, state):
    """بررسی پوزیشن‌های باز دمو و بستن خودکار روی TP1، TP2، SL یا لیکوئید"""
    open_pos = state.get("open_positions", {})
    if not open_pos:
        return

    symbols_to_remove = []

    for symbol, pos in list(open_pos.items()):
        try:
            # دریافت چند کندل اخیر برای بررسی برخورد قیمت به تارگت یا استاپ در 5 دقیقه گذشته
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=3)
            if not ohlcv:
                continue

            recent_high = max(c[2] for c in ohlcv[-2:])
            recent_low = min(c[3] for c in ohlcv[-2:])
            current_price = ohlcv[-1][4]

            side = pos['side']
            entry = pos['entry']
            sl = pos['sl']
            tp1 = pos['tp1']
            tp2 = pos['tp2']
            liq = pos['liq']
            margin = pos['remaining_margin']
            clean_name = symbol.replace('/USDT:USDT', '').replace(':USDT', '')

            # 1. بررسی لیکوئید شدن (بدترین حالت)
            is_liquidated = (side == "LONG" and recent_low <= liq) or (side == "SHORT" and recent_high >= liq)
            if is_liquidated:
                state["closed_trades"].append({
                    "symbol": clean_name, "side": side, "result": "LIQUIDATED", "pnl": -margin
                })
                symbols_to_remove.append(symbol)
                total_pnl_pct = ((state["balance"] - state["initial_balance"]) / state["initial_balance"]) * 100
                send_telegram_text(
                    f"💀 **پوزیشن دمو لیکوئید شد!**\n"
                    f"💎 ارز: `{clean_name}/USDT` ({side})\n"
                    f"💸 ضرر: `-{margin:.2f}$`\n"
                    f"💰 موجودی فعلی دمو: `{state['balance']:.2f}$` ({total_pnl_pct:+.2f}%)"
                )
                continue

            # 2. بررسی حد ضرر (SL)
            hit_sl = (side == "LONG" and recent_low <= sl) or (side == "SHORT" and recent_high >= sl)
            if hit_sl:
                price_change_pct = ((sl - entry) / entry) if side == "LONG" else ((entry - sl) / entry)
                raw_pnl = margin * LEVERAGE * price_change_pct
                fee = margin * LEVERAGE * TAKER_FEE
                net_pnl = raw_pnl - fee

                state["balance"] += (margin + net_pnl)
                state["closed_trades"].append({
                    "symbol": clean_name, "side": side, "result": "SL" if not pos['tp1_hit'] else "BE", "pnl": round(net_pnl, 2)
                })
                symbols_to_remove.append(symbol)
                total_pnl_pct = ((state["balance"] - state["initial_balance"]) / state["initial_balance"]) * 100
                status_title = "🛑 **حد ضرر (SL) فعال شد**" if not pos['tp1_hit'] else "🛡️ **بسته شد روی نقطه ورود (ریسک‌فری)**"
                send_telegram_text(
                    f"{status_title}\n"
                    f"💎 ارز: `{clean_name}/USDT` ({side})\n"
                    f"📊 سود/ضرر این بخش: `{net_pnl:+.2f}$`\n"
                    f"💰 موجودی جدید دمو: `{state['balance']:.2f}$` ({total_pnl_pct:+.2f}%)"
                )
                continue

            # 3. بررسی تارگت اول (TP1) - بستن 50% حجم و ریسک‌فری کردن مابقی
            hit_tp1 = (side == "LONG" and recent_high >= tp1) or (side == "SHORT" and recent_low <= tp1)
            if hit_tp1 and not pos['tp1_hit']:
                half_margin = margin * 0.5
                price_change_pct = ((tp1 - entry) / entry) if side == "LONG" else ((entry - tp1) / entry)
                raw_pnl = half_margin * LEVERAGE * price_change_pct
                fee = half_margin * LEVERAGE * TAKER_FEE
                net_pnl = raw_pnl - fee

                state["balance"] += (half_margin + net_pnl)
                pos['remaining_margin'] = margin - half_margin
                pos['tp1_hit'] = True
                pos['sl'] = entry  # انتقال حد ضرر به نقطه ورود (ریسک‌فری)

                total_pnl_pct = ((state["balance"] - state["initial_balance"]) / state["initial_balance"]) * 100
                send_telegram_text(
                    f"🎯 **تارگت اول (TP1) خورد! (۵۰٪ سیو سود + ریسک‌فری)**\n"
                    f"💎 ارز: `{clean_name}/USDT` ({side})\n"
                    f"💵 سود محقق شده: `+{net_pnl:.2f}$`\n"
                    f"🔒 حد ضرر به نقطه ورود (`{entry}`) منتقل شد.\n"
                    f"💰 موجودی فعلی دمو: `{state['balance']:.2f}$` ({total_pnl_pct:+.2f}%)"
                )

            # 4. بررسی تارگت دوم (TP2) - بستن کامل پوزیشن
            hit_tp2 = (side == "LONG" and recent_high >= tp2) or (side == "SHORT" and recent_low <= tp2)
            if hit_tp2:
                rem_margin = pos['remaining_margin']
                price_change_pct = ((tp2 - entry) / entry) if side == "LONG" else ((entry - tp2) / entry)
                raw_pnl = rem_margin * LEVERAGE * price_change_pct
                fee = rem_margin * LEVERAGE * TAKER_FEE
                net_pnl = raw_pnl - fee

                state["balance"] += (rem_margin + net_pnl)
                state["closed_trades"].append({
                    "symbol": clean_name, "side": side, "result": "TP2", "pnl": round(net_pnl, 2)
                })
                symbols_to_remove.append(symbol)
                total_pnl_pct = ((state["balance"] - state["initial_balance"]) / state["initial_balance"]) * 100
                send_telegram_text(
                    f"🚀 **تارگت دوم (TP2) کامل زده شد!**\n"
                    f"💎 ارز: `{clean_name}/USDT` ({side})\n"
                    f"💵 سود بخش دوم: `+{net_pnl:.2f}$`\n"
                    f"💰 موجودی جدید دمو: `{state['balance']:.2f}$` ({total_pnl_pct:+.2f}%)"
                )

            time.sleep(0.1)
        except Exception:
            continue

    for sym in symbols_to_remove:
        del state["open_positions"][sym]

def run_demo_bot():
    print("در حال اتصال به صرافی XT برای مدیریت معاملات دمو و اسکن بازار...")
    exchange = ccxt.xt({
        'enableRateLimit': True,
        'options': {'defaultType': 'swap'}
    })

    state = load_state()

    # گام اول: مدیریت و بستن پوزیشن‌های باز قبلی
    check_open_positions(exchange, state)

    # اگر ظرفیت پوزیشن‌های هم‌زمان پر است یا موجودی کم است، فعلاً پوزیشن جدید باز نکن
    if len(state["open_positions"]) >= MAX_OPEN_POSITIONS or state["balance"] < 5.0:
        save_state(state)
        print(f"ظرفیت پوزیشن‌ها پر است ({len(state['open_positions'])}/{MAX_OPEN_POSITIONS}). موجودی: {state['balance']:.2f}$")
        return

    markets = exchange.load_markets()
    symbols = [
        sym for sym, m in markets.items()
        if m.get('swap') and m.get('quote') == 'USDT' and m.get('active')
    ]

    current_time = int(time.time())
    cooldowns = state.get("cooldowns", {})

    for symbol in symbols:
        if len(state["open_positions"]) >= MAX_OPEN_POSITIONS:
            break
        if symbol in state["open_positions"]:
            continue
        if current_time - cooldowns.get(symbol, 0) < COOLDOWN_SECONDS:
            continue

        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=120)
            if not ohlcv or len(ohlcv) < 100:
                continue

            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            signal = analyze_fibo_strategy(df)

            if signal:
                # محاسبه مارجین ورود (10% از موجودی فعلی)
                trade_margin = round(state["balance"] * MARGIN_PER_TRADE_PCT, 2)
                if trade_margin < 2.0:
                    continue

                # کسر مارجین و کارمزد ورود از موجودی دمو
                entry_fee = trade_margin * LEVERAGE * TAKER_FEE
                state["balance"] -= (trade_margin + entry_fee)

