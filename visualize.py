#!/usr/bin/env python3
"""
visualize.py — Pairs Trading Backtest Visualisation
====================================================
Reads backtest_results.csv (produced by the C++ engine or the PyBind11 wrapper)
and plots a four-panel dashboard:
  1. Asset prices + entry/exit markers
  2. Kalman-estimated hedge ratio β
  3. Z-score with entry/exit threshold bands
  4. Cumulative PnL + Drawdown (twin-axis)

Usage:
  # Option A: Run the C++ binary first, then plot
  ./build/pairs_trader [ticks.csv]
  python3 visualize.py

  # Option B: Use PyBind11 directly (no CSV intermediate)
  python3 visualize.py --pybind

Requires: pandas, matplotlib, numpy
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path


# ---------------------------------------------------------------------------
# Optional PyBind11 import
# ---------------------------------------------------------------------------

def load_from_pybind(csv_path: str = "", notional: float = 1e6) -> pd.DataFrame:
    try:
        import sys
        sys.path.insert(0, "build")
        import pairs_trading_py as pt
    except ImportError as e:
        raise RuntimeError(
            "PyBind11 module not found. Build with -DBUILD_PYTHON_BINDINGS=ON.\n"
            f"Details: {e}"
        )
    records = pt.run_backtest(
        csv_path=csv_path,
        kf_delta=1e-4,
        ou_window=60,
        entry_z=2.0,
        exit_z=0.5,
        notional=notional,
    )
    return pd.DataFrame(records)


def load_from_csv(path: str = "backtest_results.csv") -> pd.DataFrame:
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Drawdown series
# ---------------------------------------------------------------------------

def compute_drawdown(cum_pnl: pd.Series) -> pd.Series:
    rolling_max = cum_pnl.cummax()
    return rolling_max - cum_pnl


# ---------------------------------------------------------------------------
# Main plot
# ---------------------------------------------------------------------------

def plot_dashboard(df: pd.DataFrame, output_path: str = "backtest_dashboard.png"):
    # Use a clean, publication-style theme
    plt.style.use("seaborn-v0_8-whitegrid")

    ENTRY_Z =  2.0
    EXIT_Z  =  0.5
    LONG_COLOR  = "#2ecc71"   # green
    SHORT_COLOR = "#e74c3c"   # red
    NEUTRAL     = "#95a5a6"
    ACCENT      = "#3498db"

    ticks = np.arange(len(df))
    drawdown = compute_drawdown(df["cum_pnl"])

    fig = plt.figure(figsize=(18, 14), facecolor="#0f1117")
    fig.suptitle(
        "Pairs Trading Backtest  |  Kalman Filter + Ornstein-Uhlenbeck Signal",
        fontsize=16, fontweight="bold", color="white", y=0.98
    )

    gs = gridspec.GridSpec(4, 1, figure=fig, hspace=0.42,
                           top=0.93, bottom=0.05, left=0.07, right=0.96)

    ax_style = dict(facecolor="#1a1d26", labelcolor="white",
                    tick_params=dict(colors="white"))

    # -----------------------------------------------------------------------
    # Panel 1: Asset prices
    # -----------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#1a1d26")
    ax1.plot(ticks, df["price_x"], color="#3498db", lw=0.8, label="Asset X (e.g. SPY)")
    ax1.plot(ticks, df["price_y"], color="#e67e22", lw=0.8, label="Asset Y (e.g. IVV)")

    # Mark entries / exits
    long_entries  = df[(df["signal"] == 1)  & (df["signal"].shift(1) != 1)].index
    short_entries = df[(df["signal"] == -1) & (df["signal"].shift(1) != -1)].index
    exits         = df[(df["signal"] == 0)  & (df["signal"].shift(1) != 0)].index

    ax1.scatter(long_entries,  df.loc[long_entries,  "price_y"],
                marker="^", color=LONG_COLOR,  s=60, zorder=5, label="Long entry")
    ax1.scatter(short_entries, df.loc[short_entries, "price_y"],
                marker="v", color=SHORT_COLOR, s=60, zorder=5, label="Short entry")
    ax1.scatter(exits,         df.loc[exits,         "price_y"],
                marker="x", color=NEUTRAL,     s=40, zorder=5, label="Exit")

    ax1.set_ylabel("Price ($)", color="white")
    ax1.tick_params(colors="white"); ax1.spines[:].set_color("#3d4052")
    ax1.legend(loc="upper left", facecolor="#1a1d26", labelcolor="white",
               fontsize=8, framealpha=0.8)
    ax1.set_title("Asset Prices with Trade Entries / Exits",
                  color="white", fontsize=10, pad=4)

    # -----------------------------------------------------------------------
    # Panel 2: Kalman hedge ratio
    # -----------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_facecolor("#1a1d26")
    ax2.plot(ticks, df["hedge_ratio"], color="#9b59b6", lw=1.0)
    ax2.axhline(df["hedge_ratio"].mean(), color="#9b59b6",
                lw=0.6, ls="--", alpha=0.6, label="Mean β")
    ax2.fill_between(ticks, df["hedge_ratio"],
                     df["hedge_ratio"].mean(), alpha=0.15, color="#9b59b6")
    ax2.set_ylabel("Hedge Ratio β", color="white")
    ax2.tick_params(colors="white"); ax2.spines[:].set_color("#3d4052")
    ax2.legend(loc="upper right", facecolor="#1a1d26", labelcolor="white",
               fontsize=8, framealpha=0.8)
    ax2.set_title("Kalman-Estimated Dynamic Hedge Ratio",
                  color="white", fontsize=10, pad=4)

    # -----------------------------------------------------------------------
    # Panel 3: Z-score
    # -----------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.set_facecolor("#1a1d26")
    ax3.plot(ticks, df["z_score"], color=ACCENT, lw=0.7, alpha=0.9)
    ax3.axhline( ENTRY_Z, color=SHORT_COLOR, lw=1.0, ls="--", label=f"+{ENTRY_Z}σ (short entry)")
    ax3.axhline(-ENTRY_Z, color=LONG_COLOR,  lw=1.0, ls="--", label=f"-{ENTRY_Z}σ (long entry)")
    ax3.axhline( EXIT_Z,  color=NEUTRAL,     lw=0.7, ls=":",  alpha=0.6)
    ax3.axhline(-EXIT_Z,  color=NEUTRAL,     lw=0.7, ls=":",  alpha=0.6)
    ax3.fill_between(ticks,  ENTRY_Z,  5, alpha=0.07, color=SHORT_COLOR)
    ax3.fill_between(ticks, -ENTRY_Z, -5, alpha=0.07, color=LONG_COLOR)
    ax3.set_ylim(-5, 5)
    ax3.set_ylabel("Z-Score", color="white")
    ax3.tick_params(colors="white"); ax3.spines[:].set_color("#3d4052")
    ax3.legend(loc="upper right", facecolor="#1a1d26", labelcolor="white",
               fontsize=8, framealpha=0.8)
    ax3.set_title("OU Z-Score Signal with Entry / Exit Bands",
                  color="white", fontsize=10, pad=4)

    # -----------------------------------------------------------------------
    # Panel 4: Cumulative PnL + Drawdown
    # -----------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.set_facecolor("#1a1d26")
    ax4_twin = ax4.twinx()
    ax4_twin.set_facecolor("#1a1d26")

    ax4.plot(ticks, df["cum_pnl"] / 1e3, color=LONG_COLOR, lw=1.2, label="Cumulative PnL ($K)")
    ax4.fill_between(ticks, 0, df["cum_pnl"] / 1e3,
                     where=df["cum_pnl"] >= 0, alpha=0.2, color=LONG_COLOR)
    ax4.fill_between(ticks, 0, df["cum_pnl"] / 1e3,
                     where=df["cum_pnl"] < 0,  alpha=0.2, color=SHORT_COLOR)

    ax4_twin.fill_between(ticks, 0, -drawdown / 1e3,
                          alpha=0.35, color=SHORT_COLOR, label="Drawdown ($K)")
    ax4_twin.set_ylabel("Drawdown ($K)", color=SHORT_COLOR)
    ax4_twin.tick_params(colors=SHORT_COLOR)
    ax4_twin.spines[:].set_color("#3d4052")

    ax4.set_ylabel("Cumulative PnL ($K)", color=LONG_COLOR)
    ax4.set_xlabel("Tick", color="white")
    ax4.tick_params(colors="white"); ax4.spines[:].set_color("#3d4052")

    legend_handles = [
        Line2D([0], [0], color=LONG_COLOR,  lw=1.2, label="Cum PnL ($K)"),
        Patch(facecolor=SHORT_COLOR, alpha=0.5, label="Drawdown ($K)")
    ]
    ax4.legend(handles=legend_handles, loc="upper left",
               facecolor="#1a1d26", labelcolor="white",
               fontsize=8, framealpha=0.8)
    ax4.set_title("Cumulative PnL & Drawdown",
                  color="white", fontsize=10, pad=4)

    # -----------------------------------------------------------------------
    # Summary stats box
    # -----------------------------------------------------------------------
    final_pnl    = df["cum_pnl"].iloc[-1]
    max_dd       = drawdown.max()
    num_trades   = int((df["signal"].diff().abs() > 0).sum())

    stats_text = (
        f"Final PnL: ${final_pnl:,.0f}  |  "
        f"Max DD: ${max_dd:,.0f}  |  "
        f"Trades: {num_trades}  |  "
        f"Ticks: {len(df):,}"
    )
    fig.text(0.5, 0.012, stats_text, ha="center", va="bottom",
             color="#aaaaaa", fontsize=9,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1d26",
                       edgecolor="#3d4052", alpha=0.9))

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"[Plot] Saved → {output_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pairs Trading Backtest Visualiser")
    parser.add_argument("--pybind",  action="store_true",
                        help="Load results from PyBind11 (run C++ in-process)")
    parser.add_argument("--csv",     default="backtest_results.csv",
                        help="Input CSV path (default: backtest_results.csv)")
    parser.add_argument("--output",  default="backtest_dashboard.png",
                        help="Output PNG path")
    args = parser.parse_args()

    if args.pybind:
        print("[Load] Running C++ backtest via PyBind11…")
        df = load_from_pybind()
    else:
        path = Path(args.csv)
        if not path.exists():
            print(f"[Info] {args.csv} not found — generating synthetic data with PyBind11…")
            try:
                df = load_from_pybind()
            except RuntimeError:
                print("[Fallback] Generating synthetic data in pure Python…")
                # Pure-Python synthetic fallback (for demo without C++ binary)
                np.random.seed(42)
                N   = 5000
                x   = np.cumprod(1 + 0.0002 * np.random.randn(N)) * 100
                rho = 0.95
                z1  = np.random.randn(N)
                z2  = np.random.randn(N)
                y   = np.cumprod(1 + 0.0002 * (rho*z1 + np.sqrt(1-rho**2)*z2)) * 100

                # Simple EWM hedge ratio
                ewm_beta = pd.Series(y).ewm(span=60).mean() / pd.Series(x).ewm(span=60).mean()
                spread   = y - ewm_beta.values * x
                z_score  = (spread - spread.mean()) / (spread.std() + 1e-8)
                signal   = np.where(z_score > 2, -1, np.where(z_score < -2, 1, 0))
                cum_pnl  = np.cumsum(signal[:-1] * np.diff(spread)) * 1e6

                df = pd.DataFrame({
                    "timestamp_ns": np.arange(N),
                    "price_x":      x,
                    "price_y":      y,
                    "hedge_ratio":  ewm_beta,
                    "spread":       spread,
                    "z_score":      z_score,
                    "signal":       signal,
                    "position_pnl": np.append(cum_pnl, 0),
                    "cum_pnl":      np.append(cum_pnl, cum_pnl[-1]),
                })
        else:
            print(f"[Load] Reading {args.csv}…")
            df = load_from_csv(args.csv)

    print(f"[Data] {len(df):,} ticks loaded.")
    plot_dashboard(df, output_path=args.output)
