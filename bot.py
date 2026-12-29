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

INITIAL_BALANCE = 200.0
RISK_PER_TRADE_PCT = 0.01    # 1.0% ریسک متعادل (~6% ماهانه در بک‌تست)
MAX_OPEN_POSITIONS = 3       # حداکثر 3 پوزیشن همزمان
MAX_PER_SIDE = 2             # حداکثر 2 پوزیشن هم‌جهت
MARGIN_CAP_PCT = 0.85
FEE_RATE = 0.0006
COOLDOWN_SECONDS = 3600      # 1 ساعت کول‌داون مطابق بک‌تست
HEARTBEAT_SECONDS = 3600
TIMEFRAME = "15m"
HTF_TIMEFRAME = "1h"

ALLOWED_SIDES = ["LONG"]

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
    """ارسال پیام به تلگرام با Fallback خودکار از sendPhoto به sendMessage"""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[TG]\n{text}\n", flush=True)
        return
    try:
        if chart_path and os.path.exists(chart_path):
            url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendPhoto"
            with open(chart_path, "rb") as photo:
                r = requests.post(
                    url,
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": text, "parse_mode": "Markdown"},
                    files={"photo": photo},
                    timeout=15
                )
            if r.status_code == 200:
                return
            print(f"TG sendPhoto failed ({r.status_code}): {r.text}", flush=True)

        # Fallback: ارسال متن ساده اگر عکس نرفت یا خطا داد
        url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendMessage"
        r2 = requests.post(
            url,
            data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"},
            timeout=15
        )
        if r2.status_code != 200:
            print(f"TG sendMessage failed ({r2.status_code}): {r2.text}", flush=True)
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
            if not ohlcv or len(ohlcv) < 3:
                remaining.append(p)
                continue

            closed_candles = ohlcv[-3:-1]
            curr_candle = ohlcv[-1]
            hi = max(max(c[2] for c in closed_candles), curr_candle[2])
            lo = min(min(c[3] for c in closed_candles), curr_candle[3])

            side, entry, sl, tp1, tp2, liq, margin = (
                p["side"], p["entry"], p["sl"], p["tp1"], p["tp2"], p["liq"], p["margin"]
            )
            exit_p, reason = None, None

            if side == "LONG":
                if lo <= liq:
                    exit_p, reason = liq, "LIQUIDATED 💀"
                elif lo <= sl:
                    exit_p, reason = sl, "STOP LOSS 🛑"
                else:
                    if not p.get("tp1_hit", False) and hi >= tp1:
                        half_notional = (margin * 0.5) * LEVERAGE
                        close_fee = half_notional * FEE_RATE
                        pnl_h = ((tp1 - entry) / entry) * half_notional - close_fee
                        demo["balance"] = round(demo["balance"] + pnl_h, 4)
                        p["margin"] = round(margin * 0.5, 4)
                        p["sl"] = entry
                        p["tp1_hit"] = True
                        free_bal = get_free_balance(demo)
                        send_tg(
                            f"✅ **TP1 تاچ شد (BOS_RSI 15m/1h)**\n"
                            f"💎 `{name}/USDT` (LONG)\n"
                            f"💰 سود خالص سیو شده: `${pnl_h:+.2f}` (کارمزد: `-${close_fee:.3f}`)\n"
                            f"🛡 پوزیشن ریسک‌فری شد.\n"
                            f"🏦 موجودی کل: `${demo['balance']:.2f}` | مانده آزاد: `${free_bal:.2f}`"
                        )
                    if p.get("tp1_hit", False) and hi >= tp2:
                        exit_p, reason = tp2, "TAKE PROFIT 2 🎯🎯"
            else:
                if hi >= liq:
                    exit_p, reason = liq, "LIQUIDATED 💀"
                elif hi >= sl:
                    exit_p, reason = sl, "STOP LOSS 🛑"
                else:
                    if not p.get("tp1_hit", False) and lo <= tp1:
                        half_notional = (margin * 0.5) * LEVERAGE
                        close_fee = half_notional * FEE_RATE
                        pnl_h = ((entry - tp1) / entry) * half_notional - close_fee
                        demo["balance"] = round(demo["balance"] + pnl_h, 4)
                        p["margin"] = round(margin * 0.5, 4)
                        p["sl"] = entry
                        p["tp1_hit"] = True
                        free_bal = get_free_balance(demo)
                        send_tg(
                            f"✅ **TP1 تاچ شد (BOS_RSI 15m/1h)**\n"
                            f"💎 `{name}/USDT` (SHORT)\n"
                            f"💰 سود خالص سیو شده: `${pnl_h:+.2f}` (کارمزد: `-${close_fee:.3f}`)\n"
                            f"🛡 پوزیشن ریسک‌فری شد.\n"
                            f"🏦 موجودی کل: `${demo['balance']:.2f}` | مانده آزاد: `${free_bal:.2f}`"
                        )
                    if p.get("tp1_hit", False) and lo <= tp2:
                        exit_p, reason = tp2, "TAKE PROFIT 2 🎯🎯"

            if exit_p is not None:
                rem_notional = p["margin"] * LEVERAGE
                if "LIQUIDATED" in reason:
                    pnl = -p["margin"]
                    close_fee = 0.0
                    demo["losses"] = demo.get("losses", 0) + 1
                else:
                    close_fee = rem_notional * FEE_RATE
                    raw = (
                        ((exit_p - entry) / entry) * rem_notional
                        if side == "LONG"
                        else ((entry - exit_p) / entry) * rem_notional
                    )
                    pnl = raw - close_fee
                    if pnl > 0 or p.get("tp1_hit", False):
                        demo["wins"] = demo.get("wins", 0) + 1
                    else:
                        demo["losses"] = demo.get("losses", 0) + 1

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


def run_bot():
    print(f"START XT DEMO BOT (BOS_RSI {TIMEFRAME}/{HTF_TIMEFRAME} | {LEVERAGE}x | ${INITIAL_BALANCE:.0f})", flush=True)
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
    free_balance = get_free_balance(demo)

    if free_balance > 5.0 and len(demo["open_positions"]) < MAX_OPEN_POSITIONS:
        markets = exchange.load_markets()
        symbols = [s for s in WHITELIST_SYMBOLS if s in markets and markets[s].get('active')]
        print(f"Scanning {len(symbols)} top crypto symbols on {TIMEFRAME}+{HTF_TIMEFRAME}...", flush=True)
        open_syms = {p["symbol"] for p in demo["open_positions"]}

        for sym in symbols:
            if len(demo["open_positions"]) >= MAX_OPEN_POSITIONS:
                break
            if sym in open_syms or (now - guard.get(sym, 0) < COOLDOWN_SECONDS):
                continue

            try:
                ohlcv_ltf = exchange.fetch_ohlcv(sym, timeframe=TIMEFRAME, limit=230)
                if not ohlcv_ltf or len(ohlcv_ltf) < MIN_CANDLES:
                    continue
                ohlcv_htf = exchange.fetch_ohlcv(sym, timeframe=HTF_TIMEFRAME, limit=70)
                if not ohlcv_htf or len(ohlcv_htf) < 55:
                    continue

                df_ltf = pd.DataFrame(ohlcv_ltf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df_htf = pd.DataFrame(ohlcv_htf, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

                sig = analyze_fibo_strategy(df_ltf, df_htf)
                if sig and sig["side"] in ALLOWED_SIDES:
                    same_side_count = sum(1 for p in demo["open_positions"] if p["side"] == sig["side"])
                    if same_side_count >= MAX_PER_SIDE:
                        continue

                    sl_pct = abs(sig['sl'] - sig['entry']) / sig['entry']
                    if sl_pct <= 0:
                        continue

                    current_free = get_free_balance(demo)
                    margin = round(
                        min(((demo["balance"] * RISK_PER_TRADE_PCT) / sl_pct) / LEVERAGE, current_free * MARGIN_CAP_PCT),
                        2
                    )
                    if margin < 1.0:
                        continue

                    notional_value = margin * LEVERAGE
                    open_fee = round(notional_value * FEE_RATE, 4)
                    if current_free < (margin + open_fee):
                        continue

                    demo["balance"] = round(demo["balance"] - open_fee, 4)
                    demo["open_positions"].append({
                        "symbol": sym,
                        "side": sig["side"],
                        "entry": sig["entry"],
                        "sl": sig["sl"],
                        "tp1": sig["tp1"],
                        "tp2": sig["tp2"],
                        "liq": sig["liq"],
                        "margin": margin,
                        "open_fee": open_fee,
                        "tp1_hit": False,
                        "opened_at": now
                    })
                    open_syms.add(sym)
                    guard[sym] = now
                    signals_found += 1

                    new_free_balance = get_free_balance(demo)
                    name = sym.replace('/USDT:USDT', '').replace(':USDT', '')
                    emoji = "🔴" if sig['side'] == "SHORT" else "🟢"
                    cap = (
                        f"{emoji} **ورود دمو BOS_RSI ({TIMEFRAME}/{HTF_TIMEFRAME} | {LEVERAGE}x)**\n"
                        f"💎 `{name}/USDT` ({sig['side']})\n"
                        f"💵 مارجین: `${margin:.2f}` (کارمزد ورود: `-${open_fee:.3f}`)\n"
                        f"🏦 موجودی کل: `${demo['balance']:.2f}` | مانده آزاد: `${new_free_balance:.2f}`\n"
                        f"🎯 ورود: `{sig['entry']}`\n"
                        f"✅ TP1: `{sig['tp1']}` | TP2: `{sig['tp2']}`\n"
                        f"🛑 SL: `{sig['sl']}` | لیکوئید: `{sig['liq']}`"
                    )

                    chart_file = f"chart_{name}.png"
                    try:
                        generate_signal_chart(df_ltf, sym, sig, chart_file)
                    except Exception as ce:
                        print(f"Chart Error: {ce}", flush=True)
                        chart_file = None

                    send_tg(cap, chart_path=chart_file)
                    if chart_file and os.path.exists(chart_file):
                        os.remove(chart_file)
                    time.sleep(0.08)
            except Exception as e:
                print(f"Error scanning {sym}: {e}", flush=True)

    if signals_found == 0 and (now - guard.get("_last_heartbeat", 0) >= HEARTBEAT_SECONDS):
        guard["_last_heartbeat"] = now
        free_bal = get_free_balance(demo)
        send_tg(
            f"💓 **گزارش وضعیت ربات (BOS_RSI {TIMEFRAME}/{HTF_TIMEFRAME} | {LEVERAGE}x)**\n"
            f"✅ اسکن انجام شد | پوزیشن‌های باز: {len(demo['open_positions'])}/{MAX_OPEN_POSITIONS}\n"
            f"🏦 موجودی کل: `${demo['balance']:.2f}` | مانده آزاد: `${free_bal:.2f}`"
        )

    save_json(GUARD_FILE, guard)
    save_json(DEMO_FILE, demo)
    print("DONE", flush=True)


if __name__ == "__main__":
    run_bot()
