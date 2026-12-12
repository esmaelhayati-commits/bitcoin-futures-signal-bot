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
RISK_PER_TRADE_PCT = 0.02
MAX_OPEN_POSITIONS = 3
FEE_RATE = 0.0006
COOLDOWN_SECONDS = 3600
HEARTBEAT_SECONDS = 3600
TIMEFRAME = "5m"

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
            ohlcv = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=24)
            if not ohlcv:
                remaining.append(p)
                continue

            hi = max(c[2] for c in ohlcv[-12:])
            lo = min(c[3] for c in ohlcv[-12:])
            side, entry, sl, tp1, tp2, liq, margin = p["side"], p["entry"], p["sl"], p["tp1"], p["tp2"], p["liq"], p["margin"]
            exit_p, reason = None, None

            if side == "LONG":
                if lo <= liq: exit_p, reason = liq, "LIQUIDATED 💀"
                elif lo <= sl: exit_p, reason = sl, "STOP LOSS 🛑"
                elif hi >= tp2: exit_p, reason = tp2, "TAKE PROFIT 2 🎯🎯"
                elif hi >= tp1 and not p.get("tp1_hit", False):
                    half_n = margin * LEVERAGE * 0.5
                    pnl_h = ((tp1 - entry) / entry) * half_n - (half_n * FEE_RATE)
                    demo["balance"] = round(demo["balance"] + pnl_h, 4)
                    p["margin"] = round(margin * 0.5, 4)
                    p["sl"] = entry
                    p["tp1_hit"] = True
                    send_tg(f"✅ **TP1 تاچ شد (دمو)**\n💎 `{name}/USDT` (LONG)\n💰 سود سیو شده: `${pnl_h:+.2f}` | ریسک‌فری شد.\n💵 موجودی: `${demo['balance']:.2f}`")
            else:
                if hi >= liq: exit_p, reason = liq, "LIQUIDATED 💀"
                elif hi >= sl: exit_p, reason = sl, "STOP LOSS 🛑"
                elif lo <= tp2: exit_p, reason = tp2, "TAKE PROFIT 2 🎯🎯"
                elif lo <= tp1 and not p.get("tp1_hit", False):
                    half_n = margin * LEVERAGE * 0.5
                    pnl_h = ((entry - tp1) / entry) * half_n - (half_n * FEE_RATE)
                    demo["balance"] = round(demo["balance"] + pnl_h, 4)
                    p["margin"] = round(margin * 0.5, 4)
                    p["sl"] = entry
                    p["tp1_hit"] = True
                    send_tg(f"✅ **TP1 تاچ شد (دمو)**\n💎 `{name}/USDT` (SHORT)\n💰 سود سیو شده: `${pnl_h:+.2f}` | ریسک‌فری شد.\n💵 موجودی: `${demo['balance']:.2f}`")

            if exit_p is not None:
                rem_n = p["margin"] * LEVERAGE
                if "LIQUIDATED" in reason:
                    pnl = -p["margin"]
                    demo["losses"] = demo.get("losses", 0) + 1
                else:
                    raw = ((exit_p - entry) / entry) * rem_n if side == "LONG" else ((entry - exit_p) / entry) * rem_n
                    pnl = raw - (rem_n * FEE_RATE)
                    if pnl > 0 or p.get("tp1_hit", False): demo["wins"] = demo.get("wins", 0) + 1
                    else: demo["losses"] = demo.get("losses", 0) + 1

                demo["balance"] = round(demo["balance"] + pnl, 4)
                demo["total_trades"] = demo.get("total_trades", 0) + 1
                tot_pnl = demo["balance"] - INITIAL_BALANCE
                wr = (demo["wins"] / demo["total_trades"] * 100) if demo["total_trades"] > 0 else 0
                send_tg(f"🔔 **پوزیشن دمو بسته شد ({reason})**\n💎 `{name}/USDT` ({side})\n📍 ورود: `{entry}` | خروج: `{exit_p}`\n💵 سود/ضرر: `${pnl:+.2f}`\n🏦 موجودی: `${demo['balance']:.2f}` (`{tot_pnl:+.2f}$`)\n📊 ترید: {demo['total_trades']} | وین‌ریت: {wr:.1f}%")
            else:
                remaining.append(p)
            time.sleep(0.1)
        except Exception as e:
            print(f"Error updating {sym}: {e}", flush=True)
            remaining.append(p)

    demo["open_positions"] = remaining
    return demo

def run_bot():
    print("START XT DEMO BOT", flush=True)
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    guard = load_json(GUARD_FILE, {})
    demo = load_json(DEMO_FILE, {
        "initial_balance": INITIAL_BALANCE,
        "balance": INITIAL_BALANCE,
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "open_positions": []
    })

    if not isinstance(demo.get("open_positions"), list):
        demo["open_positions"] = []

    now = int(time.time())
    demo = update_demo_positions(exchange, demo)
    signals_found = 0

    if demo["balance"] > 5.0 and len(demo["open_positions"]) < MAX_OPEN_POSITIONS:
        markets = exchange.load_markets()
        tickers = exchange.fetch_tickers()
        symbols = [s for s, m in markets.items() if m.get('swap') and m.get('quote') == 'USDT' and m.get('active') and (tickers.get(s, {}).get('quoteVolume', 0) or 0) >= 2_000_000]

        print(f"Scanning {len(symbols)} symbols...", flush=True)
        open_syms = {p["symbol"] for p in demo["open_positions"]}

        for sym in symbols:
            if len(demo["open_positions"]) >= MAX_OPEN_POSITIONS:
                break
            if sym in open_syms or (now - guard.get(sym, 0) < COOLDOWN_SECONDS):
                continue
            try:
                ohlcv = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=230)
                if not ohlcv or len(ohlcv) < MIN_CANDLES:
                    continue
                df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                sig = analyze_fibo_strategy(df)
                if sig:
                    sl_pct = abs(sig['sl'] - sig['entry']) / sig['entry']
                    if sl_pct <= 0:
                        continue
                    margin = round(min(((demo["balance"] * RISK_PER_TRADE_PCT) / sl_pct) / LEVERAGE, demo["balance"] * 0.30), 2)
                    if margin < 1.0:
                        continue

                    demo["open_positions"].append({
                        "symbol": sym, "side": sig["side"], "entry": sig["entry"], "sl": sig["sl"],
                        "tp1": sig["tp1"], "tp2": sig["tp2"], "liq": sig["liq"], "margin": margin,
                        "tp1_hit": False, "opened_at": now
                    })
                    open_syms.add(sym)
                    guard[sym] = now
                    signals_found += 1

                    name = sym.replace('/USDT:USDT', '').replace(':USDT', '')
                    emoji = "🔴" if sig['side'] == "SHORT" else "🟢"
                    cap = f"{emoji} **ورود دمو XT (5m | 25x)**\n💎 `{name}/USDT` ({sig['side']})\n💵 مارجین: `${margin:.2f}` از `${demo['balance']:.2f}`\n🎯 ورود: `{sig['entry']}`\n✅ TP1: `{sig['tp1']}` | TP2: `{sig['tp2']}`\n🛑 SL: `{sig['sl']}` | لیکوئید: `{sig['liq']}`"
                    
                    chart_file = f"chart_{name}.png"
                    try:
                        generate_signal_chart(df, sym, sig, chart_file)
                    except Exception as ce:
                        print(f"Chart Error: {ce}", flush=True)
                        chart_file = None

                    send_tg(cap, chart_path=chart_file)
                    if chart_file and os.path.exists(chart_file):
                        os.remove(chart_file)

                time.sleep(0.05)
            except Exception as e:
                print(f"Error scanning {sym}: {e}", flush=True)

    if signals_found == 0 and (now - guard.get("_last_heartbeat", 0) >= HEARTBEAT_SECONDS):
        guard["_last_heartbeat"] = now
        send_tg(f"💓 **گزارش وضعیت ربات**\n✅ اسکن انجام شد | پوزیشن‌های باز: {len(demo['open_positions'])}/{MAX_OPEN_POSITIONS}\n💵 موجودی فعلی: `${demo['balance']:.2f}`")

    save_json(GUARD_FILE, guard)
    save_json(DEMO_FILE, demo)
    print("DONE", flush=True)

if __name__ == "__main__":
    run_bot()
