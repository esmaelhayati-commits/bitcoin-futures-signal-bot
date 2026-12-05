import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta, timezone
import logging

# ایمپورت کردن استراتژی شما
from strategy import analyze_market

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_binance_klines(symbol="BTCUSDT", interval="15m", days=90):
    """دریافت داده‌های تاریخی از بایننس"""
    url = "https://api.binance.com/api/v3/klines"
    end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_time = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    
    all_data = []
    current_start = start_time
    
    logging.info(f"در حال دریافت داده‌های {days} روز گذشته برای {symbol}...")
    
    while current_start < end_time:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "limit": 1000
        }
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()
            if not data:
                break
            all_data.extend(data)
            current_start = data[-1][0] + 1
            time.sleep(0.1) # جلوگیری از محدودیت API
        except Exception as e:
            logging.error(f"خطا در دریافت داده: {e}")
            break

    df = pd.DataFrame(all_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'qav', 'num_trades', 'taker_base_vol', 'taker_quote_vol', 'ignore'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = df[col].astype(float)
    
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

def run_backtest(df, symbol="BTCUSDT"):
    """اجرای بک‌تست روی دیتافریم"""
    trades = []
    # برای سرعت بیشتر، از هر ۴ کندل یکبار استراتژی را چک می‌کنیم (هر ۱ ساعت)
    # در لایو، بات هر ۱۵ دقیقه چک می‌کند. اگر می‌خواهید دقیق‌تر باشد، استپ را 1 کنید.
    step = 4 
    
    logging.info(f"شروع بک‌تست روی {len(df)} کندل...")
    
    for i in range(100, len(df), step):
        # دیتای تا این لحظه
        df_slice = df.iloc[:i].copy()
        
        # زمان کندل فعلی
        current_time = df_slice['timestamp'].iloc[-1]
        
        # دریافت سیگنال
        signal = analyze_market(df_slice, symbol=symbol, now=current_time, only_closed=True)
        
        if signal['signal'] in ['LONG', 'SHORT']:
            entry_price = signal['entry']
            sl = signal['stop']
            tp = signal['target']
            side = signal['signal']
            
            # شبیه‌سازی معامله در کندل‌های بعدی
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
                
                # اگر هر دو در یک کندل لمس شدند، فرض می‌کنیم SL اول خورده (بدبینانه)
                if hit_sl and hit_tp:
                    trades.append({'result': 'LOSS', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[j]})
                    break
                elif hit_tp:
                    trades.append({'result': 'WIN', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[j]})
                    break
                elif hit_sl:
                    trades.append({'result': 'LOSS', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[j]})
                    break
            else:
                # اگر نه TP خورد نه SL (تایم‌آوت)
                trades.append({'result': 'TIMEOUT', 'entry_time': current_time, 'exit_time': df['timestamp'].iloc[i+99]})

    return pd.DataFrame(trades)

if __name__ == "__main__":
    symbol = "BTCUSDT"
    days = 90
    
    # 1. دریافت داده
    df = fetch_binance_klines(symbol=symbol, interval="15m", days=days)
    if df.empty:
        print("داده‌ای دریافت نشد.")
        exit()

    # 2. اجرای بک‌تست
    results = run_backtest(df, symbol=symbol)
    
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
        print(f"📊 نتایج بک‌تست برای {symbol} (۳ ماه گذشته)")
        print("="*40)
        print(f"تعداد کل سیگنال‌ها: {total_trades}")
        print(f"✅ معاملات برنده (TP): {wins}")
        print(f"❌ معاملات بازنده (SL): {losses}")
        print(f"⏳ معاملات تایم‌آوت: {timeouts}")
        print("-" * 40)
        print(f"🎯 وین‌ریت (Win Rate): {win_rate:.2f}%")
        print("="*40)
        
        # اگر خواستید جزئیات را ببینید:
        # print(results.head(10))
