import pandas as pd
import numpy as np
import requests
import time
import logging
from datetime import datetime, timedelta, timezone

# ایمپورت کردن استراتژی
from strategy import analyze_market

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_xt_klines(symbol="btc_usdt", interval="15m", days=90):
    """دریافت داده تاریخی از صرافی XT (اسپات)"""
    url = "https://sapi.xt.com/v4/public/kline"
    
    end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_time = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    
    all_data = []
    current_start = start_time
    
    logging.info(f"در حال دریافت داده‌های {days} روز گذشته از XT برای {symbol}...")
    
    while current_start < end_time:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "endTime": min(current_start + (1000 * 15 * 60 * 1000), end_time),
            "limit": 1000
        }
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()
            
            if data.get("rc") != 0:
                logging.error(f"خطا از سمت XT: {data.get('mc', 'Unknown error')}")
                break
                
            klines = data.get("result", [])
            if not klines:
                break
                
            all_data.extend(klines)
            
            last_ts = klines[-1]["t"]
            if last_ts <= current_start:
                break
            current_start = last_ts + 1
            
            time.sleep(0.15) # رعایت محدودیت نرخ درخواست
            
        except Exception as e:
            logging.error(f"خطا در دریافت داده از XT: {e}")
            break

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data)
    df = df.rename(columns={
        't': 'timestamp', 'o': 'open', 'h': 'high', 
        'l': 'low', 'c': 'close', 'v': 'volume'
    })
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

def run_backtest(df, symbol="btc_usdt"):
    """اجرای بک‌تست روی دیتافریم"""
    trades = []
    # استپ 4 یعنی هر 1 ساعت یکبار استراتژی چک می‌شود (چون کندل 15 دقیقه است)
    step = 4 
    
    logging.info(f"شروع بک‌تست روی {len(df)} کندل...")
    
    for i in range(100, len(df), step):
        df_slice = df.iloc[:i].copy()
        current_time = df_slice['timestamp'].iloc[-1]
        
        # دریافت سیگنال
        signal = analyze_market(df_slice, symbol=symbol, now=current_time, only_closed=True)
        
        if signal['signal'] in ['LONG', 'SHORT']:
            entry_price = signal['entry']
            sl = signal['stop']
            tp = signal['target']
            side = signal['signal']
            
            # شبیه‌سازی معامله در کندل‌های بعدی (تا سقف 100 کندل)
            for j in range(i, min(i + 100, len(df))):
                high = df['high'].iloc[j]
                low = df['low'].iloc[j]
                
                hit_tp = False
                hit_sl = False
                
                if side == 'LONG':
                    if high >= tp: hit_tp = True
                    if low <= sl: hit_sl = True
                else: # SHORT
                    if low <= tp: hit_tp = True
                    if high >= sl: hit_sl = True
                
                # بدبینانه: اگر در یک کندل هم TP و هم SL لمس شد، فرض می‌کنیم SL اول خورده
                if hit_sl:
                    trades.append({'result': 'LOSS', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[j]})
                    break
                elif hit_tp:
                    trades.append({'result': 'WIN', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[j]})
                    break
            else:
                # تایم‌آوت
                trades.append({'result': 'TIMEOUT', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[i+99]})

    return pd.DataFrame(trades)

if __name__ == "__main__":
    # تنظیمات
    symbol_xt = "btc_usdt"  # فرمت XT
    days = 90
    
    # 1. دریافت داده
    df = fetch_xt_klines(symbol=symbol_xt, interval="15m", days=days)
    if df.empty:
        print("داده‌ای دریافت نشد. لطفا اتصال اینترنت یا نماد را بررسی کنید.")
        exit()

    # 2. اجرای بک‌تست
    results = run_backtest(df, symbol=symbol_xt)
    
    # 3. محاسبه آمار
    if results.empty:
        print("هیچ سیگنالی در این بازه تولید نشد.")
    else:
        total_trades = len(results)
        wins = len(results[results['result'] == 'WIN'])
        losses = len(results[results['result'] == 'LOSS'])
        timeouts = len(results[results['result'] == 'TIMEOUT'])
        
        win_rate = (wins / (wins + losses)) * 100 if (wins + losses) > 0 else 0
        
        print("\n" + "="*40)
        print(f"📊 نتایج بک‌تست برای {symbol_xt} (۳ ماه گذشته)")
        print("="*40)
        print(f"تعداد کل سیگنال‌ها: {total_trades}")
        print(f"✅ معاملات برنده (TP): {wins}")
        print(f"❌ معاملات بازنده (SL): {losses}")
        print(f"⏳ معاملات تایم‌آوت: {timeouts}")
        print("-" * 40)
        print(f"🎯 وین‌ریت (Win Rate): {win_rate:.2f}%")
        print("="*40)
