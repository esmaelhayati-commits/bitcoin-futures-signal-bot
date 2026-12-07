import time
import ccxt
import pandas as pd
from strategy import analyze_fibo_strategy, LEVERAGE, LOOKBACK

# تنظیمات بک‌تست 90 روزه
INITIAL_BALANCE = 100.0
RISK_PER_TRADE_PCT = 0.05  # ریسک 5% از کل حساب در هر معامله (5 دلار از 100 دلار)
FEE_RATE = 0.0006          # کارمزد مجموع ورود و خروج (Taker Fee)
DAYS_BACK = 90
TIMEFRAME = '5m'

# ارزهای شاخص برای تست 90 روزه (می‌توانید ارزهای دلخواهتان را اضافه کنید)
TEST_SYMBOLS = [
    'BTC/USDT:USDT',
    'ETH/USDT:USDT',
    'SOL/USDT:USDT',
    'XRP/USDT:USDT',
    'DOGE/USDT:USDT'
]

def fetch_90_days_data(exchange, symbol, days=90):
    """دریافت کامل کندل‌های 5 دقیقه‌ای 90 روز اخیر به صورت مرحله‌ای"""
    now = exchange.milliseconds()
    since = now - (days * 24 * 60 * 60 * 1000)
    all_ohlcv = []

    print(f"در حال دانلود داده‌های {days} روز اخیر برای {symbol}...")
    while since < now:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + (5 * 60 * 1000)  # رفتن به کندل 5 دقیقه بعدی
            time.sleep(0.15)
        except Exception as e:
            print(f"خطا در دریافت داده {symbol}: {e}")
            break

    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df.drop_duplicates(subset=['timestamp'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df

def run_backtest():
    exchange = ccxt.xt({
        'enableRateLimit': True,
        'options': {'defaultType': 'swap'}
    })
    exchange.load_markets()

    balance = INITIAL_BALANCE
    peak_balance = INITIAL_BALANCE
    max_drawdown = 0.0

    total_trades = 0
    wins = 0
    losses = 0
    liquidations = 0
    trade_logs = []

    for symbol in TEST_SYMBOLS:
        df = fetch_90_days_data(exchange, symbol, DAYS_BACK)
        if len(df) < LOOKBACK + 50:
            print(f"داده کافی برای {symbol} یافت نشد.")
            continue

        print(f"شروع شبیه‌سازی روی {len(df)} کندل برای {symbol}...")
        active_pos = None

        # حرکت کندل به کندل در طول 90 روز
        for i in range(LOOKBACK, len(df)):
            candle = df.iloc[i]

            # 1. اگر پوزیشن باز داریم، بررسی حد سود، حد ضرر یا لیکوئیدیشن
            if active_pos is not None:
                side = active_pos['side']
                entry = active_pos['entry']
                sl = active_pos['sl']
                tp1 = active_pos['tp1']
                tp2 = active_pos['tp2']
                liq = active_pos['liq']
                margin = active_pos['margin']
                notional = margin * LEVERAGE

                exit_price = None
                reason = None

                if side == 'LONG':
                    if candle['low'] <= liq:
                        exit_price = liq
                        reason = 'LIQUIDATED'
                    elif candle['low'] <= sl:
                        exit_price = sl
                        reason = 'SL'
                    elif candle['high'] >= tp2:
                        exit_price = tp2
                        reason = 'TP2'
                    elif candle['high'] >= tp1 and not active_pos['tp1_hit']:
                        # بستن نصف پوزیشن در TP1 و انتقال SL به نقطه ورود (ریسک فری)
                        half_notional = notional * 0.5
                        pnl_half = ((tp1 - entry) / entry) * half_notional - (half_notional * FEE_RATE)
                        balance += pnl_half
                        active_pos['margin'] *= 0.5
                        active_pos['sl'] = entry
                        active_pos['tp1_hit'] = True

                elif side == 'SHORT':
                    if candle['high'] >= liq:
                        exit_price = liq
                        reason = 'LIQUIDATED'
                    elif candle['high'] >= sl:
                        exit_price = sl
                        reason = 'SL'
                    elif candle['low'] <= tp2:
                        exit_price = tp2
                        reason = 'TP2'
                    elif candle['low'] <= tp1 and not active_pos['tp1_hit']:
                        half_notional = notional * 0.5
                        pnl_half = ((entry - tp1) / entry) * half_notional - (half_notional * FEE_RATE)
                        balance += pnl_half
                        active_pos['margin'] *= 0.5
                        active_pos['sl'] = entry
                        active_pos['tp1_hit'] = True

                # بستن کامل پوزیشن در صورت برخورد با SL، TP2 یا لیکوئید
                if exit_price is not None:
                    rem_notional = active_pos['margin'] * LEVERAGE
                    if reason == 'LIQUIDATED':
                        pnl = -active_pos['margin']
                        liquidations += 1
                        losses += 1
                    else:
                        if side == 'LONG':
                            raw_pnl = ((exit_price - entry) / entry) * rem_notional
                        else:
                            raw_pnl = ((entry - exit_price) / entry) * rem_notional
                        pnl = raw_pnl - (rem_notional * FEE_RATE)

                        if pnl > 0 or active_pos['tp1_hit']:
                            wins += 1
                        else:
                            losses += 1

                    balance += pnl
                    total_trades += 1

                    # محاسبه بیشترین افت سرمایه (Max Drawdown)
                    if balance > peak_balance:
                        peak_balance = balance
                    dd = ((peak_balance - balance) / peak_balance) * 100
                    if dd > max_drawdown:
                        max_drawdown = dd

                    active_pos = None

                    if balance <= 5.0:
                        print("حساب در بک‌تست به زیر ۵ دلار رسید! توقف شبیه‌سازی.")
                        break

            # 2. اگر پوزیشن باز نداریم، بررسی سیگنال جدید با تابع استراتژی اصلی
            if active_pos is None and balance > 5.0:
                window_df = df.iloc[i - LOOKBACK : i + 1]
                signal = analyze_fibo_strategy(window_df)

                if signal:
                    # محاسبه حجم مارجین طوری که در صورت خوردن SL فقط 5% کل حساب ضرر شود
                    sl_distance_pct = abs(signal['sl'] - signal['entry']) / signal['entry']
                    if sl_distance_pct > 0:
                        risk_amount = balance * RISK_PER_TRADE_PCT
                        notional_size = risk_amount / sl_distance_pct
                        margin_used = min(notional_size / LEVERAGE, balance * 0.30)  # حداکثر 30% کل حساب درگیر شود

                        active_pos = {
                            'side': signal['side'],
                            'entry': signal['entry'],
                            'sl': signal['sl'],
                            'tp1': signal['tp1'],
                            'tp2': signal['tp2'],
                            'liq': signal['liq'],
                            'margin': margin_used,
                            'tp1_hit': False
                        }

    # چاپ گزارش نهایی بک‌تست 90 روزه
    win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
    net_profit = balance - INITIAL_BALANCE
    net_profit_pct = (net_profit / INITIAL_BALANCE) * 100

    print("\n" + "=" * 50)
    print(f"📊 نتیجه نهایی بک‌تست {DAYS_BACK} روزه (تایم‌فریم {TIMEFRAME} | اهرم {LEVERAGE}x)")
    print("=" * 50)
    print(f"💰 سرمایه اولیه:          ${INITIAL_BALANCE:.2f}")
    print(f"💵 موجودی نهایی:          ${balance:.2f}")
    print(f"📈 سود/ضرر خالص:          ${net_profit:+.2f} ({net_profit_pct:+.2f}%)")
    print(f"🔢 تعداد کل معاملات:      {total_trades}")
    print(f"✅ معاملات موفق (Win):    {wins}")
    print(f"❌ معاملات ناموفق (Loss): {losses}")
    print(f"💀 تعداد لیکوئید شدن:     {liquidations}")
    print(f"🎯 نرخ برد (Win Rate):    {win_rate:.2f}%")
    print(f"📉 بیشترین افت حساب (DD): {max_drawdown:.2f}%")
    print("=" * 50)

if __name__ == "__main__":
    run_backtest()
