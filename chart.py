import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def generate_signal_chart(df, symbol, sig, output_path):
    """رسم چارت مدرن شبیه TradingView با باکس سود/ضرر و برچسب قیمت‌ها"""
    plot_df = df.tail(65).reset_index(drop=True)
    n = len(plot_df)
    xs = np.arange(n)

    opens = plot_df["open"].to_numpy(dtype=float)
    highs = plot_df["high"].to_numpy(dtype=float)
    lows = plot_df["low"].to_numpy(dtype=float)
    closes = plot_df["close"].to_numpy(dtype=float)
    vols = plot_df["volume"].to_numpy(dtype=float)

    entry = float(sig["entry"])
    sl = float(sig["sl"])
    tp1 = float(sig["tp1"])
    tp2 = float(sig["tp2"])
    side = sig.get("side", "LONG")
    name = symbol.replace("/USDT:USDT", "").replace(":USDT", "")

    bg_color = "#0b0e14"
    panel_color = "#111622"
    grid_color = "#1e2636"
    up_color = "#00c896"
    down_color = "#ff4d6a"
    text_color = "#d6deeb"

    fig, (ax, ax_vol) = plt.subplots(
        2, 1,
        figsize=(10, 6.2),
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08},
        facecolor=bg_color,
    )
    ax.set_facecolor(panel_color)
    ax_vol.set_facecolor(panel_color)

    # باکس ریسک/ریوارد (شبیه TradingView)
    box_start = n - 1
    box_width = 10
    if side == "LONG":
        ax.add_patch(patches.Rectangle((box_start, entry), box_width, tp2 - entry, facecolor="#00c896", alpha=0.14, linewidth=0))
        ax.add_patch(patches.Rectangle((box_start, sl), box_width, entry - sl, facecolor="#ff4d6a", alpha=0.16, linewidth=0))
    else:
        ax.add_patch(patches.Rectangle((box_start, tp2), box_width, entry - tp2, facecolor="#00c896", alpha=0.14, linewidth=0))
        ax.add_patch(patches.Rectangle((box_start, entry), box_width, sl - entry, facecolor="#ff4d6a", alpha=0.16, linewidth=0))

    # کندل‌ها و حجم
    for i in range(n):
        is_up = closes[i] >= opens[i]
        color = up_color if is_up else down_color
        ax.plot([i, i], [lows[i], highs[i]], color=color, linewidth=1.1, zorder=2)
        body_bottom = min(opens[i], closes[i])
        body_height = max(abs(closes[i] - opens[i]), (highs.max() - lows.min()) * 0.002)
        ax.add_patch(patches.Rectangle((i - 0.32, body_bottom), 0.64, body_height, facecolor=color, edgecolor=color, linewidth=0.5, zorder=3))
        ax_vol.bar(i, vols[i], width=0.62, color=color, alpha=0.45)

    # خطوط Entry / TP / SL و برچسب سمت راست
    def _draw_level(price, color, label, linestyle="--", lw=1.2):
        ax.axhline(price, color=color, linestyle=linestyle, linewidth=lw, alpha=0.9, zorder=4)
        ax.text(
            n + 10.6, price, f" {label}: {price:.5g} ",
            color="#0b0e14" if color in ("#f0f4f8", "#00e6a8", "#38bdf8") else "#ffffff",
            fontsize=8.5, fontweight="bold", va="center", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=color, edgecolor="none", alpha=0.95),
            zorder=5,
        )

    _draw_level(tp2, "#00e6a8", "TP2", linestyle="--", lw=1.2)
    _draw_level(tp1, "#38bdf8", "TP1", linestyle="--", lw=1.2)
    _draw_level(entry, "#f0f4f8", "ENTRY", linestyle="-", lw=1.5)
    _draw_level(sl, "#ff4d6a", "SL", linestyle="--", lw=1.3)

    # تنظیم محدوده محورها
    all_prices = np.concatenate([highs, lows, np.array([entry, sl, tp1, tp2])])
    p_min, p_max = all_prices.min(), all_prices.max()
    pad = (p_max - p_min) * 0.08
    ax.set_ylim(p_min - pad, p_max + pad)
    ax.set_xlim(-1, n + 26)
    ax_vol.set_xlim(-1, n + 26)

    # تیتر و استایل
    side_color = up_color if side == "LONG" else down_color
    ax.set_title(
        f"{name}/USDT  •  {side}  •  15m / 1h  •  BOS_RSI",
        color=side_color, fontsize=13, fontweight="bold", loc="left", pad=12,
    )
    ax.grid(color=grid_color, linestyle="-", linewidth=0.6, alpha=0.6)
    ax_vol.grid(color=grid_color, linestyle="-", linewidth=0.5, alpha=0.4)

    for a in (ax, ax_vol):
        a.tick_params(colors=text_color, labelsize=8.5)
        for spine in a.spines.values():
            spine.set_color(grid_color)
    ax.set_xticklabels([])
    ax.yaxis.tick_right()
    ax_vol.yaxis.tick_right()
    ax_vol.set_ylabel("Vol", color="#7e8ea8", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=bg_color, bbox_inches="tight")
    plt.close(fig)
