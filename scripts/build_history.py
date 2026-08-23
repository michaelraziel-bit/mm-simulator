"""DEV ONLY. Build the bundled historical-returns fixture. Run once; commit the output.

    uv sync --group fixture
    uv run python scripts/build_history.py

Writes:
    data/returns.parquet    daily log PRICE returns, long format
    data/securities.json    per-ticker metadata

`yfinance` and `pandas` are used HERE and nowhere else. The running application
reads the parquet and never touches the network. See architecture.md §5.2.

----------------------------------------------------------------------------
THE DIVIDEND DOUBLE-COUNT TRAP
----------------------------------------------------------------------------
yfinance's `auto_adjust=True` (the default) returns TOTAL-RETURN closes, adjusted
for both splits and dividends. Building returns from those AND setting q > 0 in
the pricer counts the dividend twice: the simulated path drifts too low relative
to the pricer's forward, and every quote is subtly mispriced in a way that looks
like model risk but is a data bug.

So: auto_adjust=False, and use `Close` (split-adjusted, dividend-INCLUSIVE of the
price drop) rather than `Adj Close`. Dividends then enter only through the
pricer's q, which we record per ticker below.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Chosen for TAIL DIVERSITY, not just liquidity -- the point is that model risk
# should vary sharply across them. See architecture.md §5.3.
TICKERS: dict[str, str] = {
    "SPY": "Index benchmark. Persistent variance risk premium, strong negative skew",
    "QQQ": "Tech beta - higher vol, same structural shape",
    "IWM": "Small caps - different skew profile",
    "AAPL": "Mega-cap single name: earnings jumps plus a real dividend (exercises q)",
    "NVDA": "Extreme realized vol and huge earnings gaps - the steamroller in real data",
    "TSLA": "Fat tails, retail-driven flow",
    "META": "The -26% single day (3 Feb 2022) - a textbook real jump",
    "GME": "The January 2021 squeeze - the most extreme event in the window",
    "GLD": "Non-equity, calmer tails - the contrast case",
    "TLT": "Rates: negative equity correlation, regime shifts, meaningful q",
}

START = "2006-01-01"
TRADING_DAYS = 252


def build() -> int:
    DATA.mkdir(exist_ok=True)
    frames: list[pd.DataFrame] = []
    meta: dict[str, dict] = {}
    failed: list[str] = []

    for ticker, role in TICKERS.items():
        print(f"  {ticker:<6} ", end="", flush=True)
        try:
            tk = yf.Ticker(ticker)
            # auto_adjust=False so `Close` is split-adjusted but NOT
            # dividend-adjusted. See the module docstring.
            hist = tk.history(start=START, auto_adjust=False)
            if hist.empty:
                raise ValueError("empty history")

            close = hist["Close"].dropna()
            log_ret = np.log(close / close.shift(1)).dropna()
            if len(log_ret) < 250:
                raise ValueError(f"only {len(log_ret)} observations")

            frames.append(
                pd.DataFrame(
                    {
                        "ticker": ticker,
                        "date": pd.to_datetime(log_ret.index).tz_localize(None).normalize(),
                        "logret": log_ret.to_numpy(dtype="float64"),
                    }
                )
            )

            # Trailing 12m cash dividends / last price -> a static continuous
            # dividend-yield proxy for the pricer's q.
            divs = tk.dividends
            div_yield = 0.0
            if len(divs):
                cutoff = divs.index.max() - pd.Timedelta(days=365)
                div_yield = float(divs[divs.index >= cutoff].sum() / float(close.iloc[-1]))

            ann_vol = float(log_ret.std(ddof=1) * np.sqrt(TRADING_DAYS))
            meta[ticker] = {
                "role": role,
                "start": str(log_ret.index.min().date()),
                "end": str(log_ret.index.max().date()),
                "n_days": int(len(log_ret)),
                "ann_vol": round(ann_vol, 4),
                "div_yield": round(div_yield, 4),
                "daily_skew": round(float(log_ret.skew()), 3),
                "daily_excess_kurtosis": round(float(log_ret.kurtosis()), 3),
                "worst_day": round(float(log_ret.min()), 4),
                "best_day": round(float(log_ret.max()), 4),
            }
            print(
                f"{meta[ticker]['n_days']:>5} days  "
                f"{meta[ticker]['start']}..{meta[ticker]['end']}  "
                f"vol={ann_vol:.1%}  q={div_yield:.2%}  "
                f"kurt={meta[ticker]['daily_excess_kurtosis']:.1f}"
            )
        except Exception as exc:  # noqa: BLE001 - report and continue
            failed.append(ticker)
            print(f"FAILED: {exc}")

    if not frames:
        print("\nNo data retrieved. Nothing written.", file=sys.stderr)
        return 1

    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(DATA / "returns.parquet", index=False, compression="zstd")
    (DATA / "securities.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")

    size_kb = (DATA / "returns.parquet").stat().st_size / 1024
    print(f"\n  wrote data/returns.parquet  {len(out):,} rows  {size_kb:.0f} KB")
    print(f"  wrote data/securities.json  {len(meta)} tickers")
    if failed:
        print(f"  WARNING: no data for {', '.join(failed)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
