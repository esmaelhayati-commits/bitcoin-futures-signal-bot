import pandas as pd
import numpy as np
import requests
import time
import logging
from datetime import datetime, timedelta, timezone

from strategy import analyze_market

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

LEVERAGE = 25
MIN_VOLUME_USDT = 3_000_000
DAYS = 180
INTERVAL = "4h"

def get_all_futures_symbols():
    """دریافت نمادهای فیوچرز USDT-M با حجم بالای ۳ میلیون دلار"""
    # ۱. دریافت لیست نمادهای قابل معامله
    url_symbols = "https://fapi.xt.com/future/market/v1/public/cg/contracts"
    try:
        res = requests.get(url_symbols, timeout=10)
        res.raise_for_status()
        data = res.json()
        
        # بررسی ساختار پاسخ (طبق مستندات، ممکن است لیست مستقیم باشد)
        if not isinstance(data, list):
            # اگر دیکشنری بود، احتمالاً در کلید result است
            if isinstance(data, dict) and "result" in data:
                data = data["result"]
            else:
                logging.error(f"ساختار پاسخ نامعتبر برای لیست نمادها: {data}")
                return []

        symbols_with_volume = []
        for item in data:
            symbol = item.get("symbol", "")
            # فقط نمادهای USDT-M
            if not symbol.endswith("_usdt"):
                continue
            
            # فیلد target_volume حجم ۲۴ ساعته به دلار است [citation:1][citation:7]
            vol_24h = float(item.get("target_volume", 0) or 0)
            
            if vol_24h >= MIN_VOLUME_USDT:
                symbols_with_volume.append(symbol)
        
        logging.info(f"تعداد {len(symbols_with_volume)} نماد با حجم بالای {MIN_VOLUME_USDT:,} دلار پیدا شد.")
        return symbols_with_volume
    except Exception as e:
        logging.error(f"خطا در دریافت لیست نمادها: {e}")
        return []

def fetch_xt_futures_klines(symbol, interval="4h", days=180):
    """دریافت کندل از فیوچرز XT"""
    url = "https://fapi.xt.com/future/market/v1/public/q/kline"
    end_time = int(datetime.now(timezone.utc).timestamp() * 1000)
    target_start = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    
    all_data = []
    current_end = end_time
    limit = 1000
    
    while current_end > target_start:
        params = {
            "symbol": symbol,
            "interval": interval,
            "endTime": current_end,
            "limit": limit
        }
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()
            data = res.json()
            
            if data.get("returnCode") != 0:
                logging.error(f"خطا برای {symbol}: {data.get('msgInfo', 'Unknown')}")
                break
                
            klines = data.get("result", [])
            if not klines:
                break
                
            all_data = klines + all_data
            
            first_ts = klines[0]["t"]
            if first_ts >= current_end:
                break
            current_end = first_ts - 1
            time.sleep(0.1)
            
        except Exception as e:
            logging.error(f"خطا در دریافت داده {symbol}: {e}")
            break

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data)
    df = df.rename(columns={'t': 'timestamp', 'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close', 'v': 'volume'})
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.sort_values('timestamp').drop_duplicates('timestamp').reset_index(drop=True)
    df = df[df['timestamp'] >= pd.to_datetime(target_start, unit='ms', utc=True)]
    return df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]

def run_backtest(df, symbol, leverage=25):
    """اجرای بک‌تست با اعمال لورج"""
    trades = []
    step = 2  # هر 8 ساعت (چون کندل 4 ساعته است)
    
    for i in range(100, len(df), step):
        df_slice = df.iloc[:i].copy()
        current_time = df_slice['timestamp'].iloc[-1]
        
        signal = analyze_market(df_slice, symbol=symbol, now=current_time, only_closed=True)
        
        if signal['signal'] in ['LONG', 'SHORT']:
            sl = signal['stop']
            tp = signal['target']
            side = signal['signal']
            
            for j in range(i, min(i + 100, len(df))):
                high = df['high'].iloc[j]
                low = df['low'].iloc[j]
                
                hit_tp = False
                hit_sl = False
                
                if side == 'LONG':
                    if high >= tp: hit_tp = True
                    if low <= sl: hit_sl = True
                else:
                    if low <= tp: hit_tp = True
                    if high >= sl: hit_sl = True
                
                if hit_sl:
                    trades.append({'result': 'LOSS', 'pnl': -1.0 * leverage, 'symbol': symbol})
                    break
                elif hit_tp:
                    trades.append({'result': 'WIN', 'pnl': 1.5 * leverage, 'symbol': symbol})
                    break
            else:
                trades.append({'result': 'TIMEOUT', 'pnl': 0, 'symbol': symbol})

    return pd.DataFrame(trades)

if __name__ == "__main__":
    symbols = get_all_futures_symbols()
    if not symbols:
        print("هیچ نمادی پیدا نشد.")
        exit()

    all_trades = []
    
    for idx, symbol in enumerate(symbols):
        logging.info(f"پردازش {idx+1}/{len(symbols)}: {symbol}")
        
        df = fetch_xt_futures_klines(symbol, interval=INTERVAL, days=DAYS)
        if df.empty or len(df) < 200:
            logging.warning(f"داده کافی برای {symbol} وجود ندارد. رد شد.")
            continue

        results = run_backtest(df, symbol, leverage=LEVERAGE)
        if not results.empty:
            all_trades.append(results)

    if not all_trades:
        print("هیچ سیگنالی در هیچ نمادی تولید نشد.")
    else:
        final_df = pd.concat(all_trades, ignore_index=True)
        
        total_trades = len(final_df)
        wins = len(final_df[final_df['result'] == 'WIN'])
        losses = len(final_df[final_df['result'] == 'LOSS'])
        timeouts = len(final_df[final_df['result'] == 'TIMEOUT'])
        
        win_rate = (wins / (wins + losses)) * 100 if (wins + losses) > 0 else 0
        total_pnl = final_df['pnl'].sum()
        
        print("\n" + "="*50)
        print(f"📊 نتایج بک‌تست (تایم‌فریم ۴ ساعته - همه ارزهای فیوچرز XT)")
        print(f"   فیلتر: حجم > {MIN_VOLUME_USDT:,} دلار | لورج: {LEVERAGE}x | بازه: {DAYS} روز")
        print("="*50)
        print(f"تعداد نمادهای تست شده: {len(symbols)}")
        print(f"تعداد کل سیگنال‌ها: {total_trades}")
        print(f"✅ معاملات برنده (TP): {wins}")
        print(f"❌ معاملات بازنده (SL): {losses}")
        print(f"⏳ معاملات تایم‌آوت: {timeouts}")
        print("-" * 50)
        print(f"🎯 وین‌ریت (Win Rate): {win_rate:.2f}%")
        print(f"💰 مجموع سود/زیان (بر حسب واحد ریسک): {total_pnl:.2f} R")
        print("="*50)
        print("\n📈 نمادهای با بیشترین سیگنال:")
        print(final_df['symbol'].value_counts().head(5))
