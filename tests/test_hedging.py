"""Stage 3 milestone (architecture.md §15): the expectancy test.

If a hedged option does not bank the half-spread in expectation, nothing built on
top of it means anything. This is the load-bearing test of the whole engine.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.hedging import realize_trade_pnl, realize_trades_batch
from engine.paths import Dynamics, simulate_paths
from engine.pricing import PricingModel

K, T, R, SIGMA, MU = 100.0, 0.25, 0.03, 0.20, 0.09
HALF_SPREAD = 0.15
GBM = Dynamics("gbm", mu=MU, sigma=SIGMA)
MERTON = Dynamics("merton", mu=MU, sigma=SIGMA, lam=4.0, jump_mean=-0.12, jump_std=0.18)


def _run(dyn, mm, side, premium_offset, n_trades, hedge_steps, seed, S0=100.0, sigma_mm=SIGMA):
    """Realize n_trades independent contracts; return the P/L array."""
    rng = np.random.default_rng(seed)
    paths = simulate_paths(S0, dyn, hedge_steps, T / hedge_steps, n_trades, rng)
    fair = mm.price(S0, K, sigma_mm, T, "call")
    premium = fair + premium_offset if side == "sell" else fair - premium_offset
    return np.array(
        [
            realize_trade_pnl(p, mm, sigma_mm, K, T, R, "call", premium, side, 1.0)
            for p in paths
        ]
    )


# ---------------------------------------------------------------------------
# THE expectancy test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["sell", "buy"])
def test_hedged_trade_banks_the_half_spread(side):
    """Matched model, both sides, mean P/L -> +half_spread. Drift-independent."""
    mm = PricingModel("black_scholes", r=R)
    pnl = _run(GBM, mm, side, HALF_SPREAD, n_trades=40_000, hedge_steps=50, seed=1)

    stderr = pnl.std(ddof=1) / math.sqrt(len(pnl))
    assert pnl.mean() == pytest.approx(HALF_SPREAD, abs=4.0 * stderr)
    assert stderr < 0.02, "sample too small to resolve the half-spread"


@pytest.mark.parametrize("mu", [-0.15, 0.0, 0.20])
def test_expectancy_is_independent_of_drift(mu):
    """The Ito derivation says mu cancels -- in the CONTINUOUS limit.

    At finite hedge_steps a residual O(dt) bias survives (see the test below), so
    hedge finely and allow for it. Across this drift range at m=100 the predicted
    bias is under 0.005 on a 0.15 half-spread.
    """
    mm = PricingModel("black_scholes", r=R)
    dyn = Dynamics("gbm", mu=mu, sigma=SIGMA)
    pnl = _run(dyn, mm, "sell", HALF_SPREAD, n_trades=40_000, hedge_steps=100, seed=2)

    stderr = pnl.std(ddof=1) / math.sqrt(len(pnl))
    assert pnl.mean() == pytest.approx(HALF_SPREAD, abs=max(4.0 * stderr, 0.008))


@pytest.mark.parametrize("mu", [-0.30, 0.40])
def test_drift_bias_is_first_order_in_dt(mu):
    """Discrete hedging leaves a drift-dependent bias that vanishes as dt -> 0.

    Measured behaviour (and the reason the test above hedges finely): the bias is
    NEGATIVE for both signs of mu -- it is quadratic in the drift, not linear --
    and it halves each time the rebalancing count doubles. That is the leading
    gamma term of the discrete hedge,

        bias  ~=  -0.5 * Gamma * S^2 * mu^2 * T * dt

    which reproduces the observed magnitudes to within ~30%. This is a genuine
    property of discrete hedging, not a defect: drift-independence is an exact
    statement only in the continuous limit.
    """
    mm = PricingModel("black_scholes", r=R)
    dyn = Dynamics("gbm", mu=mu, sigma=SIGMA)

    biases = {}
    for m in (50, 100, 200):
        pnl = _run(dyn, mm, "sell", HALF_SPREAD, n_trades=60_000, hedge_steps=m, seed=2)
        biases[m] = pnl.mean() - HALF_SPREAD

    assert all(b < 0 for b in biases.values()), "bias is quadratic in mu, hence negative"
    # Monotone decay, roughly halving per doubling of m.
    assert abs(biases[50]) > abs(biases[100]) > abs(biases[200])
    assert 1.4 < abs(biases[50]) / abs(biases[100]) < 3.0
    assert 1.4 < abs(biases[100]) / abs(biases[200]) < 3.0
    # And it is genuinely converging to zero, not to a constant offset.
    assert abs(biases[200]) < 0.25 * HALF_SPREAD


def test_zero_spread_is_zero_expectancy():
    """Quote AT fair value and you bank nothing. The edge comes from the spread."""
    mm = PricingModel("black_scholes", r=R)
    pnl = _run(GBM, mm, "sell", 0.0, n_trades=40_000, hedge_steps=50, seed=3)

    stderr = pnl.std(ddof=1) / math.sqrt(len(pnl))
    assert abs(pnl.mean()) < 4.0 * stderr


def test_expectancy_scales_with_spread():
    mm = PricingModel("black_scholes", r=R)
    for spread in (0.05, 0.30, 0.75):
        pnl = _run(GBM, mm, "sell", spread, n_trades=25_000, hedge_steps=40, seed=4)
        stderr = pnl.std(ddof=1) / math.sqrt(len(pnl))
        assert pnl.mean() == pytest.approx(spread, abs=4.0 * stderr)


def test_puts_bank_the_spread_too():
    mm = PricingModel("black_scholes", r=R)
    rng = np.random.default_rng(5)
    paths = simulate_paths(100.0, GBM, 50, T / 50, 30_000, rng)
    fair = mm.price(100.0, K, SIGMA, T, "put")
    pnl = np.array(
        [
            realize_trade_pnl(p, mm, SIGMA, K, T, R, "put", fair + HALF_SPREAD, "sell", 1.0)
            for p in paths
        ]
    )
    stderr = pnl.std(ddof=1) / math.sqrt(len(pnl))
    assert pnl.mean() == pytest.approx(HALF_SPREAD, abs=4.0 * stderr)


# ---------------------------------------------------------------------------
# Hedging error shrinks as ~1/sqrt(hedge_steps)
# ---------------------------------------------------------------------------


def test_hedge_variance_falls_with_rebalancing_frequency():
    """Boyle-Emanuel: discrete hedging error std scales as 1/sqrt(m)."""
    mm = PricingModel("black_scholes", r=R)
    stds = {}
    for m in (10, 40, 160):
        pnl = _run(GBM, mm, "sell", HALF_SPREAD, n_trades=20_000, hedge_steps=m, seed=6)
        stds[m] = pnl.std(ddof=1)

    assert stds[10] > stds[40] > stds[160]
    # Quadrupling m should roughly halve the error. Allow a wide band.
    assert 1.5 < stds[10] / stds[40] < 2.6
    assert 1.5 < stds[40] / stds[160] < 2.6


# ---------------------------------------------------------------------------
# Model mismatch -- the steamroller
# ---------------------------------------------------------------------------


def test_mismatched_model_destroys_the_edge():
    """BS-hedging a jumpy world: mean edge collapses and the tail blows out."""
    mm = PricingModel("black_scholes", r=R)

    matched = _run(GBM, mm, "sell", HALF_SPREAD, n_trades=30_000, hedge_steps=50, seed=7)
    jumpy = _run(MERTON, mm, "sell", HALF_SPREAD, n_trades=30_000, hedge_steps=50, seed=7)

    assert jumpy.mean() < matched.mean() - 0.05, "jumps must eat the spread"
    assert jumpy.std(ddof=1) > 3.0 * matched.std(ddof=1), "tail risk must explode"
    assert np.percentile(jumpy, 1.0) < np.percentile(matched, 1.0)


def test_right_model_restores_the_edge_in_a_jumpy_world():
    """Merton pricing + Merton path: the spread comes back."""
    mm = PricingModel("merton", r=R, lam=MERTON.lam, mu_j=MERTON.jump_mean,
                      sigma_j=MERTON.jump_std)
    pnl = _run(MERTON, mm, "sell", HALF_SPREAD, n_trades=40_000, hedge_steps=50, seed=8)

    stderr = pnl.std(ddof=1) / math.sqrt(len(pnl))
    assert pnl.mean() == pytest.approx(HALF_SPREAD, abs=4.0 * stderr)

    naive = PricingModel("black_scholes", r=R)
    bad = _run(MERTON, naive, "sell", HALF_SPREAD, n_trades=40_000, hedge_steps=50, seed=8)
    assert pnl.mean() > bad.mean()


# ---------------------------------------------------------------------------
# Structure and plumbing
# ---------------------------------------------------------------------------


def test_deterministic_path_gives_exact_replication():
    """Zero vol: the hedge replicates perfectly, so P/L is exactly the spread.

    With sigma -> 0 the underlying grows deterministically at mu, there is no
    hedging error, and the realized P/L must equal premium - fair to numerical
    precision. Any residual here is a bug in the financing or discounting.
    """
    mm = PricingModel("black_scholes", r=R)
    S0, m = 100.0, 200
    dth = T / m
    # Deterministic path drifting at the RISK-FREE rate, so the model's own
    # forward is realized exactly.
    path = S0 * np.exp(R * dth * np.arange(m + 1))

    fair = mm.price(S0, K, 1e-8, T, "call")
    pnl = realize_trade_pnl(path, mm, 1e-8, K, T, R, "call", fair + HALF_SPREAD, "sell", 1.0)
    assert pnl == pytest.approx(HALF_SPREAD, abs=1e-6)


def test_quantity_scales_pnl_linearly():
    mm = PricingModel("black_scholes", r=R)
    rng = np.random.default_rng(9)
    path = simulate_paths(100.0, GBM, 30, T / 30, 1, rng)[0]
    fair = mm.price(100.0, K, SIGMA, T, "call")

    one = realize_trade_pnl(path, mm, SIGMA, K, T, R, "call", fair + 0.15, "sell", 1.0)
    ten = realize_trade_pnl(path, mm, SIGMA, K, T, R, "call", fair + 0.15, "sell", 10.0)
    assert ten == pytest.approx(10.0 * one, rel=1e-12)


def test_buy_and_sell_are_symmetric_on_the_same_path():
    """Same path, quotes equidistant from fair -> both realize the same edge."""
    mm = PricingModel("black_scholes", r=R)
    rng = np.random.default_rng(10)
    path = simulate_paths(100.0, GBM, 40, T / 40, 1, rng)[0]
    fair = mm.price(100.0, K, SIGMA, T, "call")

    sold = realize_trade_pnl(path, mm, SIGMA, K, T, R, "call", fair + 0.15, "sell", 1.0)
    bought = realize_trade_pnl(path, mm, SIGMA, K, T, R, "call", fair - 0.15, "buy", 1.0)
    # P/L = premium - fair for a sale, fair - premium for a purchase, plus a
    # hedging residual that is equal and opposite on the same path.
    assert sold + bought == pytest.approx(2.0 * 0.15, abs=1e-9)


def test_batch_matches_scalar():
    """The vectorized path must be numerically identical, not merely close."""
    mm = PricingModel("merton", r=R, lam=2.0, mu_j=-0.08, sigma_j=0.15)
    rng = np.random.default_rng(11)
    n, m = 200, 25
    paths = simulate_paths(100.0, MERTON, m, T / m, n, rng)
    premiums = np.full(n, 4.2)
    sides = np.where(np.arange(n) % 2 == 0, 1, -1)

    batch = realize_trades_batch(paths, mm, SIGMA, K, T, R, "call", premiums, sides, 1.0)
    scalar = np.array(
        [
            realize_trade_pnl(
                paths[i], mm, SIGMA, K, T, R, "call", premiums[i],
                "buy" if sides[i] > 0 else "sell", 1.0,
            )
            for i in range(n)
        ]
    )
    np.testing.assert_allclose(batch, scalar, rtol=1e-12, atol=1e-12)


def test_rejects_degenerate_path():
    mm = PricingModel("black_scholes", r=R)
    with pytest.raises(ValueError, match="at least two points"):
        realize_trade_pnl(np.array([100.0]), mm, SIGMA, K, T, R, "call", 4.0, "sell", 1.0)
