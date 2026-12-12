import os
import time
import ccxt
import pandas as pd
import requests
from strategy import analyze_fibo_strategy, LEVERAGE, MIN_CANDLES

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TG_BASE = "https://" + "api." + "telegram.org/bot"

INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.02
FEE_RATE = 0.0006
TIMEFRAME = "5m"
DAYS = 90
SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "ADA/USDT:USDT",
    "AVAX/USDT:USDT",
    "LINK/USDT:USDT",
    "SUI/USDT:USDT",
    "NEAR/USDT:USDT"
]

def send_tg(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    try:
        url = f"{TG_BASE}{TELEGRAM_BOT_TOKEN}/sendMessage"
        requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "Markdown"}, timeout=15)
    except Exception as e:
        print(f"TG Error: {e}", flush=True)

def fetch_90d_ohlcv(exchange, symbol, days=90):
    since = exchange.milliseconds() - (days * 24 * 60 * 60 * 1000)
    all_ohlcv = []
    while since < exchange.milliseconds():
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            time.sleep(0.15)
        except Exception as e:
            print(f"Error fetching {symbol}: {e}", flush=True)
            break
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def run_backtest():
    print(f"--- شروع بک‌تست {DAYS} روزه روی {len(SYMBOLS)} ارز برتر ---", flush=True)
    exchange = ccxt.xt({'enableRateLimit': True, 'options': {'defaultType': 'swap'}})
    
    balance = INITIAL_BALANCE
    total_trades = 0
    wins = 0
    losses = 0
    liquidations = 0
    max_drawdown = 0.0
    peak_balance = INITIAL_BALANCE

    for sym in SYMBOLS:
        print(f"در حال دریافت دیتای 90 روزه {sym}...", flush=True)
        df = fetch_90d_ohlcv(exchange, sym, DAYS)
        if len(df) < MIN_CANDLES + 100:
            continue

        sym_trades = 0
        sym_wins = 0
        sym_pnl = 0.0
        in_position = False
        pos = {}

        for i in range(MIN_CANDLES, len(df) - 1):
            curr_candle = df.iloc[i]
            hi = curr_candle['high']
            lo = curr_candle['low']

            if in_position:
                side, entry, sl, tp1, tp2, liq, margin = pos['side'], pos['entry'], pos['sl'], pos['tp1'], pos['tp2'], pos['liq'], pos['margin']
                exit_p, reason = None, None

                if side == "LONG":
                    if lo <= liq: exit_p, reason = liq, "LIQ"
                    elif lo <= sl: exit_p, reason = sl, "SL"
                    elif hi >= tp2: exit_p, reason = tp2, "TP2"
                    elif hi >= tp1 and not pos['tp1_hit']:
                        half_notional = (margin * 0.5) * LEVERAGE
                        pnl_h = ((tp1 - entry) / entry) * half_notional - (half_notional * FEE_RATE)
                        balance += pnl_h
                        sym_pnl += pnl_h
                        pos['margin'] = margin * 0.5
                        pos['sl'] = entry
                        pos['tp1_hit'] = True
                else:
                    if hi >= liq: exit_p, reason = liq, "LIQ"
                    elif hi >= sl: exit_p, reason = sl, "SL"
                    elif lo <= tp2: exit_p, reason = tp2, "TP2"
                    elif lo <= tp1 and not pos['tp1_hit']:
                        half_notional = (margin * 0.5) * LEVERAGE
                        pnl_h = ((entry - tp1) / entry) * half_notional - (half_notional * FEE_RATE)
                        balance += pnl_h
                        sym_pnl += pnl_h
                        pos['margin'] = margin * 0.5
                        pos['sl'] = entry
                        pos['tp1_hit'] = True

                if exit_p is not None:
                    rem_notional = pos['margin'] * LEVERAGE
                    if reason == "LIQ":
                        pnl = -pos['margin']
                        liquidations += 1
                        losses += 1
                    else:
                        raw = ((exit_p - entry) / entry) * rem_notional if side == "LONG" else ((entry - exit_p) / entry) * rem_notional
                        pnl = raw - (rem_notional * FEE_RATE)
                        if pnl > 0 or pos['tp1_hit']:
                            wins += 1
                            sym_wins += 1
                        else:
                            losses += 1

                    balance += pnl
                    sym_pnl += pnl
                    total_trades += 1
                    sym_trades += 1
                    in_position = False

                    if balance > peak_balance:
                        peak_balance = balance
                    dd = (peak_balance - balance) / peak_balance * 100
                    if dd > max_drawdown:
                        max_drawdown = dd

                    if balance <= 5.0:
                        break
            else:
                window_df = df.iloc[i-230:i+1]
                sig = analyze_fibo_strategy(window_df)
                if sig:
                    sl_pct = abs(sig['sl'] - sig['entry']) / sig['entry']
                    if sl_pct > 0:
                        margin = min(((balance * RISK_PER_TRADE_PCT) / sl_pct) / LEVERAGE, balance * 0.30)
                        open_fee = (margin * LEVERAGE) * FEE_RATE
                        if margin >= 1.0 and balance > (margin + open_fee):
                            balance -= open_fee
                            sym_pnl -= open_fee
                            in_position = True
                            pos = {
                                'side': sig['side'], 'entry': sig['entry'], 'sl': sig['sl'],
                                'tp1': sig['tp1'], 'tp2': sig['tp2'], 'liq': sig['liq'],
                                'margin': margin, 'tp1_hit': False
                            }

        wr_sym = (sym_wins / sym_trades * 100) if sym_trades > 0 else 0
        print(f"نتیجه {sym}: ترید={sym_trades} | وین‌ریت={wr_sym:.1f}% | سود/ضرر={sym_pnl:+.2f}$", flush=True)

    total_wr = (wins / total_trades * 100) if total_trades > 0 else 0
    net_profit = balance - INITIAL_BALANCE
    net_pct = (net_profit / INITIAL_BALANCE) * 100

    summary = (
        f"📊 **نتیجه بک‌تست {DAYS} روزه ({TIMEFRAME} | {LEVERAGE}x)**\n"
        f"💰 سرمایه اولیه: `${INITIAL_BALANCE:.2f}`\n"
        f"🏦 موجودی نهایی: `${balance:.2f}` (`{net_profit:+.2f}$` | `{net_pct:+.1f}%`)\n"
        f"📈 کل معاملات: `{total_trades}` (برد: `{wins}` | باخت: `{losses}` | لیکوئید: `{liquidations}`)\n"
        f"🎯 وین‌ریت کل: `{total_wr:.1f}%`\n"
        f"📉 بیشترین افت سرمایه: `{max_drawdown:.1f}%`"
    )
    print("\n" + summary, flush=True)
    send_tg(summary)

if __name__ == "__main__":
    run_backtest()
