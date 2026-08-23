"""Delta-hedged realization of a single option trade.

When a contract trades, the desk does not warehouse it. We simulate that
option's entire hedged life to expiry under the TRUE process -- with the market
maker hedging using ITS OWN model delta -- discount back to trade time, and bank
the result.

Why this yields the half-spread in expectation
----------------------------------------------
A continuously delta-hedged option's discounted P/L equals `premium - fair`,
independent of the real-world drift. Selling at ask = fair + half_spread banks
+half_spread; buying at bid = fair - half_spread banks +half_spread too. Both
sides, regardless of which way the underlying goes. See architecture.md §6.4 for
the Ito derivation.

Where it breaks is the whole point of the app:
  1. Discrete rebalancing leaves a gamma-driven residual, mean ~0 with variance
     falling roughly as 1/hedge_steps.
  2. With jumps the Black-Scholes PDE identity fails --
     V(S e^Y) - V(S) != Delta * S * (e^Y - 1) -- and because the option is convex
     that gap is systematically adverse to a short position. That inequality IS
     the steamroller.

`realize_trade_pnl` takes the path as an ARGUMENT rather than drawing it. That
keeps this module pure and lets the caller decide whether the option's life comes
from a synthetic process or a real historical window.
"""

from __future__ import annotations

import math

import numpy as np

from engine.pricing import PricingModel


def realize_trade_pnl(
    path: np.ndarray,
    mm: PricingModel,
    sigma_mm: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    premium: float,
    side: str,
    qty: float,
) -> float:
    """Full-life, delta-hedged P/L of one option trade, PV'd to trade time.

    Parameters
    ----------
    path : the underlying over the option's life under the TRUE process, length
           hedge_steps + 1, starting at the spot when the trade printed.
    mm : the market maker's pricer. The hedge uses THIS delta, right or wrong.
    side : "sell" if the client lifted our ask, "buy" if they hit our bid.
    """
    m = len(path) - 1
    if m < 1:
        raise ValueError("path must contain at least two points")

    dth = T / m
    growth = math.exp(r * dth)  # one-step financing factor for the hedge

    # Signed option position: long (+) if we bought, short (-) if we sold.
    n_opt = qty if side == "buy" else -qty

    # Premium cash flow at trade time. Sold => receive; bought => pay.
    pnl = (premium * qty) if side == "sell" else (-premium * qty)

    for j in range(m):
        # The option's own remaining maturity decays across its life. It is the
        # contract that ages here, not the rolling one the desk quotes.
        s_rem = T - j * dth
        delta = mm.delta(path[j], K, sigma_mm, s_rem, option_type)
        h = -n_opt * delta  # units of underlying to be (model-)delta-neutral

        # The increment is S_{j+1} - S_j*exp(r*dth), NOT S_{j+1} - S_j: the hedge
        # is funded by borrowing h*S_j at r, so the position must beat its
        # financing cost. This is exactly what makes the result drift-independent.
        pnl += math.exp(-r * (j * dth)) * h * (path[j + 1] - path[j] * growth)

    payoff = max(path[m] - K, 0.0) if option_type == "call" else max(K - path[m], 0.0)
    pnl += math.exp(-r * T) * n_opt * payoff
    return float(pnl)


def realize_trades_batch(
    paths: np.ndarray,
    mm: PricingModel,
    sigma_mm: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    premiums: np.ndarray,
    sides: np.ndarray,
    qty: float,
) -> np.ndarray:
    """Vectorized realization of many trades sharing (T, hedge_steps).

    `paths` is (n_trades, m+1); `sides` is +1 for buy, -1 for sell.

    Hoists the delta evaluation out of Python by computing one column of the
    hedge at a time across every trade at once -- so the interpreter runs m
    iterations instead of n_trades * m. Mathematically identical to calling
    `realize_trade_pnl` per row; `test_batch_matches_scalar` pins that down.
    """
    n_trades, m = paths.shape[0], paths.shape[1] - 1
    dth = T / m
    growth = math.exp(r * dth)

    n_opt = np.where(sides > 0, qty, -qty).astype(float)
    pnl = np.where(sides > 0, -premiums * qty, premiums * qty).astype(float)

    for j in range(m):
        s_rem = T - j * dth
        # Still a Python loop over trades for the delta, because PricingModel is
        # scalar. This is the hot spot §12 targets first.
        deltas = np.fromiter(
            (mm.delta(s, K, sigma_mm, s_rem, option_type) for s in paths[:, j]),
            dtype=float,
            count=n_trades,
        )
        h = -n_opt * deltas
        pnl += math.exp(-r * (j * dth)) * h * (paths[:, j + 1] - paths[:, j] * growth)

    terminal = paths[:, m]
    payoff = (
        np.maximum(terminal - K, 0.0) if option_type == "call" else np.maximum(K - terminal, 0.0)
    )
    pnl += math.exp(-r * T) * n_opt * payoff
    return pnl
