"""Stage 1 milestones (architecture.md §15) plus the §16.3 pricing suite."""

from __future__ import annotations

import math

import pytest

from engine.pricing import (
    PricingModel,
    gbs_delta,
    gbs_greeks,
    gbs_price,
    merton_delta,
    merton_price,
    norm_cdf,
)

# A grid wide enough to catch tail and short-maturity problems.
MONEYNESS = [60.0, 80.0, 100.0, 130.0, 180.0]
MATURITIES = [0.05, 0.25, 1.0, 3.0]
YIELDS = [0.0, 0.02, 0.05, 0.10]
JUMPS = dict(lam=1.5, mu_j=-0.08, sigma_j=0.15)

K, R, SIGMA = 100.0, 0.03, 0.20


def _merton(S, K_, T, r, q, sigma, option_type):
    return merton_price(S, K_, T, r, q, sigma, option_type=option_type, **JUMPS)


# ---------------------------------------------------------------------------
# Normal CDF -- the erfc form must not collapse in the far-left tail
# ---------------------------------------------------------------------------


def test_norm_cdf_basic():
    assert norm_cdf(0.0) == pytest.approx(0.5)
    assert norm_cdf(1.96) == pytest.approx(0.975, abs=1e-4)
    assert norm_cdf(-1.96) == pytest.approx(0.025, abs=1e-4)


def test_norm_cdf_far_tail_does_not_underflow():
    """The naive 0.5*(1+erf(x/sqrt2)) returns exactly 0.0 here. erfc must not."""
    assert norm_cdf(-10.0) > 0.0
    assert norm_cdf(-10.0) == pytest.approx(7.619853024160526e-24, rel=1e-9)
    assert norm_cdf(-20.0) > 0.0
    assert norm_cdf(-38.0) > 0.0


# ---------------------------------------------------------------------------
# Put-call parity: C - P = S e^{-qT} - K e^{-rT}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", YIELDS)
@pytest.mark.parametrize("T", MATURITIES)
@pytest.mark.parametrize("S", MONEYNESS)
def test_put_call_parity_gbs(S, T, q):
    b = R - q
    c = gbs_price(S, K, T, R, b, SIGMA, "call")
    p = gbs_price(S, K, T, R, b, SIGMA, "put")
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-R * T), abs=1e-11)


@pytest.mark.parametrize("q", YIELDS)
@pytest.mark.parametrize("T", MATURITIES)
@pytest.mark.parametrize("S", MONEYNESS)
def test_put_call_parity_merton(S, T, q):
    """Parity is model-free, so it must hold for the jump series too."""
    c = _merton(S, K, T, R, q, SIGMA, "call")
    p = _merton(S, K, T, R, q, SIGMA, "put")
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-R * T), abs=1e-10)


# ---------------------------------------------------------------------------
# Merton vs Black-Scholes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.0, 0.03])
@pytest.mark.parametrize("T", MATURITIES)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_merton_at_least_bs(T, q, option_type):
    """Convexity plus fat tails add value at the same diffusive sigma."""
    bs = gbs_price(K, K, T, R, R - q, SIGMA, option_type)
    mj = _merton(K, K, T, R, q, SIGMA, option_type)
    assert mj >= bs - 1e-12


@pytest.mark.parametrize("q", [0.0, 0.03, 0.07])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_merton_collapses_to_bs_when_lam_zero(q, option_type):
    a = merton_price(K, K, 0.5, R, q, SIGMA, lam=0.0, mu_j=-0.05, sigma_j=0.1,
                     option_type=option_type)
    b = gbs_price(K, K, 0.5, R, R - q, SIGMA, option_type)
    assert a == b


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_merton_collapses_to_bs_when_jumps_are_degenerate(option_type):
    """lam > 0 but mu_j = sigma_j = 0 means every 'jump' multiplies by exp(0)=1."""
    a = merton_price(K, K, 0.5, R, 0.0, SIGMA, lam=3.0, mu_j=0.0, sigma_j=0.0,
                     option_type=option_type)
    b = gbs_price(K, K, 0.5, R, R, SIGMA, option_type)
    assert a == pytest.approx(b, abs=1e-10)


# ---------------------------------------------------------------------------
# Delta bounds: call in [0, e^{-qT}], put in [-e^{-qT}, 0]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", YIELDS)
@pytest.mark.parametrize("T", MATURITIES)
@pytest.mark.parametrize("S", MONEYNESS)
def test_delta_bounds(S, T, q):
    cap = math.exp(-q * T)
    for delta_fn in (
        lambda t: gbs_delta(S, K, T, R, R - q, SIGMA, t),
        lambda t: merton_delta(S, K, T, R, q, SIGMA, option_type=t, **JUMPS),
    ):
        c, p = delta_fn("call"), delta_fn("put")
        assert 0.0 <= c <= cap + 1e-12
        assert -cap - 1e-12 <= p <= 0.0
        # Parity of deltas: dC/dS - dP/dS = e^{-qT}
        assert c - p == pytest.approx(cap, abs=1e-10)


# ---------------------------------------------------------------------------
# Greeks against finite differences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [0.0, 0.04])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greeks_vs_finite_difference(q, option_type):
    S, T, b, h = 100.0, 0.5, R - q, 1e-5
    g = gbs_greeks(S, K, T, R, b, SIGMA, option_type)

    def px(s=S, sig=SIGMA, t=T):
        return gbs_price(s, K, t, R, b, sig, option_type)

    assert g["delta"] == pytest.approx((px(s=S + h) - px(s=S - h)) / (2 * h), rel=1e-6)
    assert g["vega"] == pytest.approx((px(sig=SIGMA + h) - px(sig=SIGMA - h)) / (2 * h), rel=1e-6)
    # theta = dV/dt = -dV/dT with b held fixed
    assert g["theta"] == pytest.approx(-(px(t=T + h) - px(t=T - h)) / (2 * h), rel=1e-6)
    # Gamma needs a coarser bump: the second difference loses ~half its digits
    # to cancellation at h=1e-5, so compare at h=1e-2 with a loose tolerance.
    hg = 1e-2
    fd_gamma = (px(s=S + hg) - 2 * px() + px(s=S - hg)) / (hg * hg)
    assert g["gamma"] == pytest.approx(fd_gamma, rel=1e-4)


def test_gamma_and_vega_identical_for_call_and_put():
    c = gbs_greeks(105.0, K, 0.5, R, R - 0.02, SIGMA, "call")
    p = gbs_greeks(105.0, K, 0.5, R, R - 0.02, SIGMA, "put")
    assert c["gamma"] == pytest.approx(p["gamma"], rel=1e-12)
    assert c["vega"] == pytest.approx(p["vega"], rel=1e-12)


def test_merton_delta_vs_finite_difference():
    S, T, q, h = 100.0, 0.5, 0.02, 1e-4
    analytic = merton_delta(S, K, T, R, q, SIGMA, option_type="call", **JUMPS)
    fd = (_merton(S + h, K, T, R, q, SIGMA, "call")
          - _merton(S - h, K, T, R, q, SIGMA, "call")) / (2 * h)
    assert analytic == pytest.approx(fd, rel=1e-6)


# ---------------------------------------------------------------------------
# Degenerate limits -- the hedge loop evaluates delta at tiny remaining maturity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_expiry_is_intrinsic(option_type):
    for S in MONEYNESS:
        want = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        assert gbs_price(S, K, 0.0, R, R, SIGMA, option_type) == want
        assert _merton(S, K, 0.0, R, 0.0, SIGMA, option_type) == want


def test_expiry_delta_is_step_function():
    assert gbs_delta(110.0, K, 0.0, R, R, SIGMA, "call") == 1.0
    assert gbs_delta(90.0, K, 0.0, R, R, SIGMA, "call") == 0.0
    assert gbs_delta(90.0, K, 0.0, R, R, SIGMA, "put") == -1.0
    assert gbs_delta(110.0, K, 0.0, R, R, SIGMA, "put") == 0.0


def test_zero_vol_does_not_divide_by_zero():
    """Floored, not crashed: value collapses to the discounted forward intrinsic."""
    v = gbs_price(120.0, K, 1.0, R, R, 0.0, "call")
    assert math.isfinite(v)
    assert v == pytest.approx(120.0 - K * math.exp(-R), abs=1e-9)


def test_tiny_maturity_is_finite():
    """The last hedge rebalance sits at a very small remaining maturity."""
    for T in (1e-8, 1e-10, 1e-14):
        assert math.isfinite(gbs_price(100.0, K, T, R, R, SIGMA, "call"))
        assert math.isfinite(gbs_delta(100.0, K, T, R, R, SIGMA, "call"))


def test_deep_otm_is_positive_not_zero():
    """Where the naive erf form would return exactly 0."""
    v = gbs_price(20.0, K, 0.1, R, R, 0.15, "call")
    assert v > 0.0
    assert math.isfinite(v)


# ---------------------------------------------------------------------------
# The PricingModel adapter
# ---------------------------------------------------------------------------


def test_pricing_model_dispatches_correctly():
    bs = PricingModel("black_scholes", r=R, q=0.02)
    mj = PricingModel("merton", r=R, q=0.02, **{"lam": 1.5, "mu_j": -0.08, "sigma_j": 0.15})

    assert bs.price(100.0, K, SIGMA, 0.5) == gbs_price(100.0, K, 0.5, R, R - 0.02, SIGMA, "call")
    assert mj.price(100.0, K, SIGMA, 0.5) == _merton(100.0, K, 0.5, R, 0.02, SIGMA, "call")
    assert mj.price(100.0, K, SIGMA, 0.5) > bs.price(100.0, K, SIGMA, 0.5)

    assert bs.delta(100.0, K, SIGMA, 0.5) == gbs_delta(100.0, K, 0.5, R, R - 0.02, SIGMA, "call")


def test_pricing_model_sigma_is_a_call_argument():
    """The MM's vol belief varies per call; r/q/jumps are fixed instance state."""
    mm = PricingModel("black_scholes", r=R, q=0.0)
    assert mm.price(100.0, K, 0.40, 0.5) > mm.price(100.0, K, 0.20, 0.5)
