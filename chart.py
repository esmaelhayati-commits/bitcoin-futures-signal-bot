import mplfinance as mpf
import pandas as pd
import os

def generate_signal_chart(df, symbol, signal_data, output_path="signal_chart.png"):
    """
    رسم چارت کندل‌استیک 5 دقیقه همراه با سطوح فیبوناچی، ورود، حد ضرر و حد سود
    """
    plot_df = df.tail(60).copy()
    plot_df['timestamp'] = pd.to_datetime(plot_df['timestamp'], unit='ms')
    plot_df.set_index('timestamp', inplace=True)

    fibs = signal_data['fib_levels']
    side = signal_data['side']

    # تعریف خطوط افقی (فیبوناچی + نقاط معامله)
    hlines = [
        fibs['0.0'],
        fibs['0.382'],
        fibs['0.5'],
        fibs['0.618'],
        fibs['0.786'],
        fibs['1.0'],
        signal_data['entry'],
        signal_data['sl'],
        signal_data['tp1']
    ]

    colors = [
        '#787b86',  # 0.0
        '#ff9800',  # 0.382
        '#4caf50',  # 0.5
        '#009688',  # 0.618 (سطح طلایی)
        '#2196f3',  # 0.786
        '#787b86',  # 1.0
        '#ffffff',  # Entry (سفید)
        '#f44336',  # Stop Loss (قرمز)
        '#00e676'   # Take Profit 1 (سبز روشن)
    ]

    linestyles = ['--', ':', ':', '-', ':', '--', '-', '-.', '-.']
    linewidths = [0.8, 0.8, 1.0, 1.2, 0.8, 0.8, 1.5, 1.3, 1.3]

    # تنظیم استایل تیره (مشابه تریدینگ‌ویو)
    mc = mpf.make_marketcolors(up='#26a69a', down='#ef5350', inherit=True)
    style = mpf.make_mpf_style(
        base_mpf_style='nightclouds',
        marketcolors=mc,
        gridcolor='#2a2e39',
        facecolor='#131722',
        figcolor='#131722'
    )

    clean_symbol = symbol.replace('/USDT:USDT', '').replace(':USDT', '')
    title = f"{clean_symbol} (5m) | {side} 25x | Entry: {signal_data['entry']} | SL: {signal_data['sl']} | TP1: {signal_data['tp1']}"

    mpf.plot(
        plot_df,
        type='candle',
        style=style,
        title=title,
        ylabel='Price (USDT)',
        volume=True,
        hlines=dict(hlines=hlines, colors=colors, linestyle=linestyles, linewidths=linewidths),
        savefig=dict(fname=output_path, dpi=150, bbox_inches='tight'),
        figsize=(12, 7)
    )

    return output_path
