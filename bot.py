import os
import json
import time
import ccxt
import pandas as pd
import requests
from strategy import analyze_fibo_strategy, LEVERAGE
from chart import generate_signal_chart

# دریافت اطلاعات تلگرام از تنظیمات امنیتی گیت‌هاب (Secrets)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

STATE_FILE = "signal_guard_state.json"
COOLDOWN_SECONDS = 3600  # جلوگیری از ارسال مجدد سیگنال روی یک ارز تا 1 ساعت
TIMEFRAME = "5m"

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def send_telegram_signal(symbol, signal, chart_path):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[TEST MODE] Signal found for {symbol}: {signal}")
        return

    clean_name = symbol.replace('/USDT:USDT', '').replace(':USDT', '')
    emoji = "🔴" if signal['side'] == "SHORT" else "🟢"
    direction_fa = "شورت (ریزش 📉)" if signal['side'] == "SHORT" else "لانگ (صعود 📈)"

    caption = (
        f"{emoji} **سیگنال فیوچرز صرافی XT (تایم‌فریم ۵ دقیقه)**\n\n"
        f"💎 **ارز:** `{clean_name}/USDT`\n"
        f"🧭 **جهت:** {direction_fa}\n"
        f"⚡ **اهرم پیشنهادی:** {LEVERAGE}x (حالت Isolated)\n\n"
        f"🎯 **نقطه ورود:** `{signal['entry']}`\n"
        f"✅ **حد سود اول (TP1):** `{signal['tp1']}`\n"
        f"✅ **حد سود دوم (TP2):** `{signal['tp2']}`\n"
        f"🛑 **حد ضرر (SL):** `{signal['sl']}`\n"
        f"🛡 **لیکوئید تقریبی (25x):** `{signal['liq']}`\n"
        f"⚠️ **ریسک مارجین تا SL:** `{signal['margin_risk_pct']}%`\n\n"
        f"📊 _استراتژی: پولبک فیبوناچی + تاییدیه مومنتوم و حجم_"
    )

    url = f"https://telegram.org{TELEGRAM_BOT_TOKEN}/sendPhoto"
    with open(chart_path, "rb") as photo:
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "caption": caption,
            "parse_mode": "Markdown"
        }
        files = {"photo": photo}
        try:
            response = requests.post(url, data=payload, files=files, timeout=15)
            response.raise_for_status()
            print(f"Signal sent to Telegram for {clean_name}")
        except Exception as e:
            print(f"Telegram Error for {clean_name}: {e}")

def run_scanner():
    print("در حال اتصال به بازار فیوچرز صرافی XT...")
    exchange = ccxt.xt({
        'enableRateLimit': True,
        'options': {
            'defaultType': 'swap',
        }
    })

    markets = exchange.load_markets()
    symbols = [
        sym for sym, m in markets.items()
        if m.get('swap') and m.get('quote') == 'USDT' and m.get('active')
    ]

    print(f"تعداد {len(symbols)} جفت‌ارز فیوچرز پیدا شد. شروع اسکن...")
    state = load_state()
    current_time = int(time.time())
    signals_found = 0

    for symbol in symbols:
        # بررسی Cooldown (جلوگیری از اسپم روی یک ارز)
        last_sent = state.get(symbol, 0)
        if current_time - last_sent < COOLDOWN_SECONDS:
            continue

        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=120)
            if not ohlcv or len(ohlcv) < 100:
                continue

            df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            signal = analyze_fibo_strategy(df)

            if signal:
                print(f"سیگنال جدید روی {symbol} پیدا شد! در حال رسم چارت...")
                chart_path = generate_signal_chart(df, symbol, signal)
                send_telegram_signal(symbol, signal, chart_path)
                state[symbol] = current_time
                signals_found += 1

                if os.path.exists(chart_path):
                    os.remove(chart_path)

            time.sleep(0.12)  # رعایت محدودیت درخواست‌های صرافی XT

        except Exception as e:
            # رد شدن از ارزهایی که دیتای ناقص یا خطای موقت دارند
            continue

    save_state(state)
    print(f"اسکن تمام شد. تعداد سیگنال‌های ارسال شده: {signals_found}")

if __name__ == "__main__":
    run_scanner()
