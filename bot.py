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
TG_BASE = "https://" + "api." + "telegram.org/bot"

GUARD_FILE = "signal_guard_state.json"
DEMO_FILE = "live_trader_state.json"

INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.04
MAX_OPEN_POSITIONS = 3
FEE_RATE = 0.0006
COOLDOWN_SECONDS = 14400
HEARTBEAT_SECONDS = 3600
TIMEFRAME = "1h"

def load_json(filepath, default_data):
    result = default_data.copy()
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    result.update(data)
        except Exception:
            pass
    return result

def save_json(filepath, data):
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)

def get_free_balance(demo):
    locked_margin = sum(p.get("margin", 0) for p in demo.get("open_positions", []))
    return round(max(0.0, demo["balance"] - locked_margin), 2)

def send_tg(text, chart_path=None):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[TG]\n{text}\n", flush=True)
        return
    try:
        if chart_path and os.path.exists(chart_path):
            url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendPhoto"
            with open(chart_path, "rb") as photo:
                requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "caption": text, "parse_mode": "Markdown"}, files={"photo": photo}, timeout=15)
        else:
            url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendMessage"
            requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=15)
    except Exception as e:
        print(f"TG Error: {e}", flush=True)

def update_demo_positions(exchange, demo):
    open_pos = demo.get("open_positions", [])
    if not isinstance(open_pos, list) or not open_pos:
        demo["open_positions"] = []
        return demo

    remaining = []
    for p in open_pos:
        sym = p["symbol"]
        name = sym.replace('/USDT:USDT', '').replace(':USDT', '')
        try:
            ohlcv = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=6)
            if not ohlcv:
                remaining.append(p)
                continue

            hi = max(c[2] for c in ohlcv[-3:])
            lo = min(c[3] for c in ohlcv[-3:])
            side, entry, sl, tp1, tp2, liq, margin = p["side"], p["entry"], p["sl"], p["tp1"], p["tp2"], p["liq"], p["margin"]
            exit_p, reason = None, None

            if side == "LONG":
                if lo <= liq: exit_p, reason = liq, "LIQUIDATED 💀"
                elif lo <= sl: exit_p, reason = sl, "STOP LOSS 🛑"
                elif hi >= tp2: exit_p, reason = tp2, "TAKE PROFIT 2 🎯🎯"
                elif hi >= tp1 and not p.get("tp1_hit", False):
                    half_notional = (margin * 0.5) * LEVERAGE
                    close_fee = half_notional * FEE_RATE
                    pnl_h = ((tp1 - entry) / entry) * half_notional - close_fee
                    demo["balance"] = round(demo["balance"] + pnl_h, 4)
                    p["margin"] = round(margin * 0.5, 4)
                    p["sl"] = entry
                    p["tp1_hit"] = True
                    free_bal = get_free_balance(demo)
                    send_tg(
                        f"✅ **TP1 تاچ شد (دمو 1h)**\n"
                        f"💎 `{name}/USDT` (LONG)\n"
                        f"💰 سود خالص سیو شده: `${pnl_h:+.2f}` (کارمزد: `-${close_fee:.3f}`)\n"
                        f"🛡 پوزیشن ریسک‌فری شد.\n"
                        f"🏦 موجودی کل: `${demo['balance']:.2f}` | مانده آزاد: `${free_bal:.2f}`"
                    )
            else:
                if hi >= liq: exit_p, reason = liq, "LIQUIDATED 💀"
                elif hi >= sl: exit_p, reason = sl, "STOP LOSS 🛑"
                elif lo <= tp2: exit_p, reason = tp2, "TAKE PROFIT 2 🎯🎯"
                elif lo <= tp1 and not p.get("tp1_hit", False):
                    half_notional = (margin * 0.5) * LEVERAGE
                    close_fee = half_notional * FEE_RATE
                    pnl_h = ((entry - tp1) / entry) * half_notional - close_fee
                    demo["balance"] = round(demo["balance"] + pnl_h, 4)
                    p["margin"] = round(margin * 0.5, 4)
                    p["sl"] = entry
                    p["tp1_hit"] = True
                    free_bal = get_free_balance(demo)
                    send_tg(
                        f"✅ **TP1 تاچ شد (دمو 1h)**\n"
                        f"💎 `{name}/USDT` (SHORT)\n"
                        f"💰 سود خالص سیو شده: `${pnl_h:+.2f}` (کارمزد: `-${close_fee:.3f}`)\n"
                        f"🛡 پوزیشن ریسک‌فری شد.\n"
                        f"🏦 موجودی کل: `${demo['balance']:.2f}` | مانده آزاد: `${free_bal:.2f}`"
                    )

            if exit_p is not None:
                rem_notional = p["margin"] * LEVERAGE
                if "LIQUIDATED" in reason:
                    pnl = -p["margin"]
                    close_fee = 0.0
                    demo["losses"] = demo.get("losses", 0) + 1
                else:
                    close_fee = rem_notional * FEE_RATE
                    raw = ((exit_p - entry) / entry) * rem_notional if side == "LONG" else ((entry - exit_p) / entry) * rem_notional
                    pnl = raw - close_fee
                    if pnl > 0 or p.get("tp1_hit", False): demo["wins"] = demo.get("wins", 0) + 1
                    else: demo["losses"] = demo.get("losses", 0) + 1

                demo["balance"] = round(demo["balance"] + pnl, 4)
                demo["total_trades"] = demo.get("total_trades", 0) + 1
                tot_pnl = demo["balance"] - INITIAL_BALANCE
                wr = (demo["wins"] / demo["total_trades"] * 100) if demo["total_trades"] > 0 else 0

                locked_others = sum(op.get("margin", 0) for op in remaining)
                free_bal = round(max(0.0, demo["balance"] - locked_others), 2)

                send_tg(
                    f"🔔 **پوزیشن دمو بسته شد ({reason})**\n"
                    f"💎 `{name}/USDT` ({side})\n"
                    f"📍 ورود: `{entry}` | خروج: `{exit_p}`\n"
                    f"💵 سود/ضرر خالص: `${pnl:+.2f}` (کارمزد خروج: `-${close_fee:.3f}`)\n"
                    f"🏦 موجودی کل: `${demo['balance']:.2f}` (`{tot_pnl:+.2f}$`)\n"
                    f"💳 مانده آزاد: `${free_bal:.2f}`\n"
                    f"📊 ترید: {demo['total_trades']} | وین‌ریت: {wr:.1f}%"
                )
            else:
                remaining.append(p)
            time.sleep(0.1)
        except Exception as e:
            print(f"Error updating {sym}: {e}", flush=True)
            remaining.append(p)

    demo["open_positions"] = remaining
    return demo
