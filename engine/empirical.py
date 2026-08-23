"""Empirical path dynamics: real securities as the true data-generating process.

Beyond GBM and Merton, the world can move the way NVDA or GME actually moved --
real volatility clustering, real earnings gaps, real crashes, and skew/kurtosis
that no two-parameter jump model reproduces.

Data is a FIXTURE, not an integration: `scripts/build_history.py` runs once,
offline, and commits `data/returns.parquet`. Nothing here touches the network.
Parquet is read through pyarrow so pandas stays out of the runtime dependencies.

Two sub-modes (architecture.md §5.4):
  historical_replay    - walk the actual return sequence. Deterministic.
  historical_bootstrap - stationary block resample. Stochastic, so seeds work.

Under empirical dynamics there is no closed-form fair value, so the "truth" must
itself be ESTIMATED -- see `build_truth_grid`. That estimation error is a third,
visible source of model risk on top of model-form error and hedging error.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

TRADING_DAYS = 252
DT = 1.0 / TRADING_DAYS

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class FixtureError(RuntimeError):
    """The bundled history is missing, malformed, or lacks a requested series."""


# ---------------------------------------------------------------------------
# The bundled fixture
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Fixture:
    """Bundled daily log PRICE returns for a small set of real securities.

    Returns are split-adjusted but NOT dividend-adjusted -- dividends enter only
    through the pricer's `q`, which `div_yield` supplies. Using total-return
    series here and setting q > 0 would double-count the dividend (§5.2).
    """

    returns_by_ticker: dict[str, np.ndarray]
    dates_by_ticker: dict[str, np.ndarray]
    meta: dict[str, dict]

    # -- loading ------------------------------------------------------------

    @classmethod
    def load(cls, data_dir: Path | None = None) -> Fixture:
        import pyarrow.parquet as pq

        data_dir = data_dir or _DATA_DIR
        parquet = data_dir / "returns.parquet"
        meta_path = data_dir / "securities.json"
        if not parquet.exists():
            raise FixtureError(
                f"{parquet} not found. Generate it once with:\n"
                f"    uv sync --group fixture\n"
                f"    uv run python scripts/build_history.py"
            )

        table = pq.read_table(parquet)
        tickers = table.column("ticker").to_numpy(zero_copy_only=False)
        dates = table.column("date").to_numpy(zero_copy_only=False)
        logret = table.column("logret").to_numpy(zero_copy_only=False).astype(np.float64)

        returns_by: dict[str, np.ndarray] = {}
        dates_by: dict[str, np.ndarray] = {}
        for ticker in np.unique(tickers):
            mask = tickers == ticker
            # Rows are written in date order per ticker, but sort defensively:
            # replay indexing depends on it.
            order = np.argsort(dates[mask], kind="stable")
            returns_by[str(ticker)] = np.ascontiguousarray(logret[mask][order])
            dates_by[str(ticker)] = dates[mask][order]

        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return cls(returns_by, dates_by, meta)

    # -- accessors ----------------------------------------------------------

    @property
    def tickers(self) -> list[str]:
        return sorted(self.returns_by_ticker)

    def returns(self, ticker: str) -> np.ndarray:
        try:
            return self.returns_by_ticker[ticker]
        except KeyError:
            raise FixtureError(
                f"unknown security {ticker!r}; available: {', '.join(self.tickers)}"
            ) from None

    def ann_vol(self, ticker: str) -> float:
        return float(self.returns(ticker).std(ddof=1) * math.sqrt(TRADING_DAYS))

    def div_yield(self, ticker: str) -> float:
        return float(self.meta.get(ticker, {}).get("div_yield", 0.0))

    def index_of(self, ticker: str, start: str | date) -> int:
        """First observation on or after `start`. Raises if past the end."""
        dates = self.dates_by_ticker[ticker] if ticker in self.dates_by_ticker else None
        if dates is None:
            raise FixtureError(f"unknown security {ticker!r}")
        target = np.datetime64(str(start)[:10])
        idx = int(np.searchsorted(dates.astype("datetime64[D]"), target, side="left"))
        if idx >= len(dates):
            raise FixtureError(
                f"{ticker}: start_date {start} is after the last observation "
                f"({self.meta.get(ticker, {}).get('end', 'unknown')})"
            )
        return idx

    def describe(self) -> dict[str, dict]:
        """Metadata for GET /api/securities. Recomputes vol from the actual data."""
        out: dict[str, dict] = {}
        for ticker in self.tickers:
            rec = dict(self.meta.get(ticker, {}))
            rec["ann_vol"] = round(self.ann_vol(ticker), 4)
            rec["n_days"] = int(len(self.returns(ticker)))
            out[ticker] = rec
        return out


# ---------------------------------------------------------------------------
# Stationary (moving-block) bootstrap
# ---------------------------------------------------------------------------
#
# IID resampling preserves the marginal distribution -- fat tails, skew,
# kurtosis -- but DESTROYS volatility clustering and every autocorrelation,
# leaving "GBM with a fat-tailed marginal". Blocks keep within-block clustering.
# Geometric block lengths (Politis-Romano) make the resample stationary, avoiding
# the edge artifacts of fixed blocks. block_len = 1 recovers the IID bootstrap.


def bootstrap_indices(
    n_source: int,
    shape: tuple[int, int],
    block_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Stationary-bootstrap index matrix of the given (n_paths, n_steps) shape.

    Vectorized across paths; the loop runs over STEPS (typically ~63 for a
    3-month contract), not paths, so drawing 50k paths stays cheap.
    """
    n_paths, n_steps = shape
    p = 1.0 / max(block_len, 1.0)

    idx = np.empty((n_paths, n_steps), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_source, n_paths)
    if n_steps > 1:
        restart = rng.random((n_paths, n_steps - 1)) < p
        fresh = rng.integers(0, n_source, (n_paths, n_steps - 1))
        for j in range(1, n_steps):
            # Continue the block (wrapping around) or start a fresh one.
            idx[:, j] = np.where(restart[:, j - 1], fresh[:, j - 1], (idx[:, j - 1] + 1) % n_source)
    return idx


def bootstrap_returns(
    source: np.ndarray,
    shape: tuple[int, int],
    block_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Resampled log returns, shape (n_paths, n_steps)."""
    return source[bootstrap_indices(len(source), shape, block_len, rng)]


# ---------------------------------------------------------------------------
# Risk-neutralization
# ---------------------------------------------------------------------------


def risk_neutralize(source: np.ndarray, r: float, q: float, dt: float = DT) -> np.ndarray:
    """Mean-correcting transform onto a martingale measure.

    Historical returns carry a real-world drift; pricing needs a measure under
    which the discounted, dividend-adjusted price is a martingale. Shift the
    centred log returns by a constant chosen so that, EXACTLY,

        E[exp(x_hat)] = exp((r - q) * dt)

    Every higher moment -- skew, kurtosis, and under block resampling the
    clustering -- is preserved untouched. This is the standard construction for
    empirical/bootstrap option pricing.

    The rigorous alternative is the Esscher transform, which tilts the measure
    exponentially rather than shifting it. It has a cleaner economic
    justification, costs a root-solve, and changes higher moments.
    """
    centred = source - source.mean()
    c = float(np.mean(np.exp(centred)))
    return centred + ((r - q) * dt - math.log(c))


# ---------------------------------------------------------------------------
# The truth grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TruthGrid:
    """Monte Carlo fair value of the rolling contract vs log-moneyness.

    Values are PER UNIT STRIKE, so one grid serves every strike:
    V(S, K) = K * interp(ln(S/K)). Because the contract rolls at CONSTANT
    maturity T (the rolling-contract design decision), the grid is
    one-dimensional -- a decisive simplification.
    """

    xs: np.ndarray  # log-moneyness knots, ln(S/K)
    values: np.ndarray  # discounted expected payoff per unit strike
    stderrs: np.ndarray  # MC standard error at each knot
    n_paths: int

    @property
    def mean_stderr(self) -> float:
        return float(self.stderrs.mean())

    def value(self, S: float, K: float) -> float:
        """Interpolated fair value. Clamps at the edges rather than extrapolating."""
        x = math.log(S / K)
        return float(K * np.interp(x, self.xs, self.values))

    def stderr(self, S: float, K: float) -> float:
        x = math.log(S / K)
        return float(K * np.interp(x, self.xs, self.stderrs))

    def in_range(self, S: float, K: float) -> bool:
        x = math.log(S / K)
        return bool(self.xs[0] <= x <= self.xs[-1])


#: Knot spacing in log-moneyness, and the bounds on how many knots we will build.
_KNOT_SPACING = 0.01
_MIN_KNOTS = 121
_MAX_KNOTS = 1501
#: Hard ceiling on |ln(S/K)|. S/K = e^6 is ~400x -- past this the option is pure
#: intrinsic and the grid adds nothing.
_X_CEILING = 6.0


def grid_bounds_for(spine: np.ndarray, K: float, margin: float = 0.15) -> tuple[float, float]:
    """Log-moneyness bounds that cover an actual price path, with margin.

    Sizing the grid to the path is what keeps a run like GME/2020 honest: that
    spine rises 33x, so a fixed +/-0.6 window would leave 209 of 251 ticks
    clamped to the grid edge and report a truth value of ~86 against a model
    price of ~3220. Always cover at least the default window so ordinary runs
    get consistent resolution.
    """
    logm = np.log(np.asarray(spine, dtype=float) / K)
    lo = float(np.clip(min(logm.min() - margin, -0.6), -_X_CEILING, 0.0))
    hi = float(np.clip(max(logm.max() + margin, 0.6), 0.0, _X_CEILING))
    return lo, hi


def build_truth_grid(
    source: np.ndarray,
    T: float,
    r: float,
    q: float,
    option_type: str,
    block_len: float,
    rng: np.random.Generator,
    n_paths: int = 50_000,
    x_lo: float = -0.6,
    x_hi: float = 0.6,
    n_knots: int | None = None,
) -> TruthGrid:
    """Risk-neutral Monte Carlo value of the rolling contract, on a moneyness grid.

    Pricing every tick by Monte Carlo would be catastrophically slow, so build
    once per run and interpolate -- the per-tick cost drops to a table lookup.

    The grid is ONE-dimensional because the contract rolls at constant maturity
    T. That falls straight out of the rolling-contract design decision and is
    what makes this affordable at all.

    Pass `x_lo`/`x_hi` from `grid_bounds_for(spine, K)` so the grid actually
    covers the path being simulated.
    """
    n_days = max(1, round(T * TRADING_DAYS))
    rn = risk_neutralize(source, r, q, DT)

    # Terminal S_T / S_0 under the risk-neutral empirical measure.
    draws = bootstrap_returns(rn, (n_paths, n_days), block_len, rng)
    ratio = np.exp(draws.sum(axis=1))

    if n_knots is None:
        n_knots = int(np.clip(round((x_hi - x_lo) / _KNOT_SPACING) + 1, _MIN_KNOTS, _MAX_KNOTS))
    xs = np.linspace(x_lo, x_hi, n_knots)
    disc = math.exp(-r * T)
    values = np.empty(n_knots)
    stderrs = np.empty(n_knots)

    root_n = math.sqrt(n_paths)
    for j, x in enumerate(xs):
        # Per unit strike: S/K = e^x, so the payoff is (e^x * ratio - 1)^+.
        moneyness = math.exp(x) * ratio
        payoff = (
            np.maximum(moneyness - 1.0, 0.0)
            if option_type == "call"
            else np.maximum(1.0 - moneyness, 0.0)
        )
        values[j] = disc * payoff.mean()
        stderrs[j] = disc * payoff.std(ddof=1) / root_n

    return TruthGrid(xs=xs, values=values, stderrs=stderrs, n_paths=n_paths)


# ---------------------------------------------------------------------------
# Spine and option-life increment sources
# ---------------------------------------------------------------------------


def replay_increments(source: np.ndarray, start: int, n: int) -> np.ndarray:
    """The actual historical window. Raises rather than truncating."""
    if start + n > len(source):
        raise FixtureError(
            f"replay needs {n} trading days from index {start}, but only "
            f"{len(source) - start} remain in the series"
        )
    return source[start : start + n]


def scale_to_vol(source: np.ndarray, target_ann_vol: float) -> np.ndarray:
    """Rescale returns to a target annualized vol, preserving SHAPE.

    Isolates skew/kurtosis/clustering from the vol level, so you can ask whether
    a model fails because the vol is wrong or because the shape is wrong.
    """
    current = source.std(ddof=1) * math.sqrt(TRADING_DAYS)
    if current <= 0.0:
        return source
    return source * (target_ann_vol / current)
