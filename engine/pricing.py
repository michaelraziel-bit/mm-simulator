"""Closed-form option pricing: generalized Black-Scholes and Merton jump-diffusion.

Everything here is built on ONE primitive -- a generalized Black-Scholes-Merton
price parameterized by a cost of carry `b`:

    b = r        non-dividend-paying stock
    b = r - q    stock/index with continuous dividend yield q
    b = 0        futures (Black-76)
    b = r - r_f  FX

Merton (1976) is then a Poisson-weighted sum of those, one term per possible
jump count. See architecture.md §4.

This module is deliberately model-agnostic: the simulator asks a `PricingModel`
for (price, delta) and never learns which model produced them. That seam is what
lets the market maker's belief disagree with the truth.

Conventions: time in years; rates, yields and vols annualized; European exercise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Normal CDF / PDF
# ---------------------------------------------------------------------------
# Deliberately NOT scipy.stats.norm: scipy's scalar path costs tens of
# microseconds of dispatch overhead per call, and _ncdf sits in the innermost
# hedge loop (architecture.md §12).
#
# Use erfc, NOT 0.5*(1 + erf(x/sqrt(2))). The two are algebraically identical
# but the erf form catastrophically cancels in the far-left tail, where
# 1 + erf(x) rounds to exactly 1.0. Measured:
#
#     x        0.5*erfc(-x/sqrt2)        0.5*(1 + erf(x/sqrt2))
#    -6        9.865876450377e-10        9.865876449133e-10     (4 digits lost)
#   -10        7.619853024161e-24        0.0                    (total loss)
#   -20        2.753624118606e-89        0.0                    (total loss)
#
# Deep-OTM strikes and the last rebalance points of a hedge live out there.

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)

# Floor for the degenerate T -> 0 / sigma -> 0 limits. Reproduces the correct
# +/- infinity behaviour of d1/d2 by moneyness instead of dividing by zero.
_EPS = 1e-12


def norm_cdf(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def norm_pdf(x: float) -> float:
    """Standard normal PDF."""
    return _INV_SQRT2PI * math.exp(-0.5 * x * x)


def _d1_d2(S: float, K: float, b: float, sigma: float, T: float) -> tuple[float, float]:
    """Generalized d1, d2 with cost of carry b.

        d1 = [ln(S/K) + (b + sigma^2/2) T] / (sigma sqrt(T))
        d2 = d1 - sigma sqrt(T)
    """
    if T <= 0.0 or sigma <= 0.0:
        T = max(T, _EPS)
        sigma = max(sigma, _EPS)
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (b + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    return d1, d1 - sigma * sqrt_T


def _intrinsic(S: float, K: float, option_type: str) -> float:
    return max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)


# ---------------------------------------------------------------------------
# Generalized Black-Scholes-Merton
# ---------------------------------------------------------------------------


def gbs_price(
    S: float,
    K: float,
    T: float,
    r: float,
    b: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """Generalized Black-Scholes-Merton price.

    `r` discounts; `b` carries. b = r - q for a continuous dividend yield q;
    b = r recovers textbook Black-Scholes.
    """
    if T <= 0.0:
        return _intrinsic(S, K, option_type)

    d1, d2 = _d1_d2(S, K, b, sigma, T)
    carry = math.exp((b - r) * T)
    disc = math.exp(-r * T)
    if option_type == "call":
        return S * carry * norm_cdf(d1) - K * disc * norm_cdf(d2)
    return K * disc * norm_cdf(-d2) - S * carry * norm_cdf(-d1)


def gbs_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    b: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """dPrice/dS. This is what the market maker hedges with.

    Bounded by exp((b-r)T) in magnitude -- i.e. exp(-qT) for a dividend yield q.
    """
    if T <= 0.0:
        # Step function of moneyness at expiry.
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0

    d1, _ = _d1_d2(S, K, b, sigma, T)
    carry = math.exp((b - r) * T)
    if option_type == "call":
        return carry * norm_cdf(d1)
    return carry * (norm_cdf(d1) - 1.0)


def gbs_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    b: float,
    sigma: float,
    option_type: str = "call",
) -> dict[str, float]:
    """Full first/second-order greek set for a risk display.

    Not on the hot path -- the simulator only ever calls price() and delta().
    Kept as the natural extension point for a greeks panel.

    vega is per 1.0 of vol (i.e. per 100 vol points); theta is dV/dt per year.
    """
    if T <= 0.0 or sigma <= 0.0:
        return {
            "delta": gbs_delta(S, K, T, r, b, sigma, option_type),
            "gamma": 0.0,
            "vega": 0.0,
            "theta": 0.0,
        }

    d1, d2 = _d1_d2(S, K, b, sigma, T)
    sqrt_T = math.sqrt(T)
    pdf = norm_pdf(d1)
    carry = math.exp((b - r) * T)
    disc = math.exp(-r * T)

    gamma = carry * pdf / (S * sigma * sqrt_T)
    vega = S * carry * pdf * sqrt_T

    decay = -S * carry * pdf * sigma / (2.0 * sqrt_T)
    if option_type == "call":
        theta = decay - (b - r) * S * carry * norm_cdf(d1) - r * K * disc * norm_cdf(d2)
    else:
        theta = decay + (b - r) * S * carry * norm_cdf(-d1) + r * K * disc * norm_cdf(-d2)

    return {
        "delta": gbs_delta(S, K, T, r, b, sigma, option_type),
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
    }


# ---------------------------------------------------------------------------
# Merton jump-diffusion
# ---------------------------------------------------------------------------
#
# Conditional on exactly n jumps before maturity the terminal price is again
# log-normal -- the variance absorbs n*sigma_j^2 and the drift n*(mu_j +
# sigma_j^2/2). So conditionally the option is a GBS price with shifted vol and
# drift, and averaging over the Poisson law of n gives a closed-form series.
#
#   k    = exp(mu_j + sigma_j^2/2) - 1        mean proportional jump size
#   lam' = lam * (1 + k)                      risk-neutral jump intensity
#   w_n  = exp(-lam'T) (lam'T)^n / n!         Poisson weights at intensity lam'
#   sigma_n^2 = sigma^2 + n*sigma_j^2 / T     conditional variance
#   r_n  = r - lam*k + n*ln(1+k)/T            conditional DISCOUNT rate
#   b_n  = r_n - q                            conditional COST OF CARRY
#
# The dividend generalization is subtle: keep r_n as the discount and set the
# carry to b_n = r_n - q. Subtracting q from r_n everywhere is WRONG -- the
# conditional forward and the conditional discount factor move differently.
# Verified against an independent spot-shift formulation (1e-14), a 1.5M-path
# Monte Carlo, and generalized put-call parity. See architecture.md §4.5.

_N_TERMS = 60  # backstop; the break condition normally fires long before this
_WEIGHT_FLOOR = 1e-15


def _merton_terms(T: float, lam: float, mu_j: float, sigma_j: float):
    """Yield (weight, sigma_n, r_n_offset) for each Poisson term.

    `r_n_offset` is r_n - r, so callers add their own r. Weights are computed in
    log space via lgamma: the direct form overflows n! and underflows (lam'T)^n
    for even modest n.
    """
    k = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lam_T = lam * (1.0 + k) * T
    log_lam_T = math.log(lam_T) if lam_T > 0.0 else float("-inf")
    ln_1pk = mu_j + 0.5 * sigma_j * sigma_j  # == ln(1 + k)

    for n in range(_N_TERMS):
        log_w = -lam_T + n * log_lam_T - math.lgamma(n + 1)
        weight = math.exp(log_w)
        # BOTH conditions are required. Poisson weights are not monotonically
        # decreasing in n -- they rise to a mode near n = lam'T and only then
        # decay. For large lam'T the n=0 weight is exp(-lam'T), which can itself
        # be below the floor; breaking on magnitude alone would terminate the
        # series immediately and return a wildly wrong price.
        if weight < _WEIGHT_FLOOR and n > lam_T + 10.0:
            break
        yield weight, n, -lam * k + n * ln_1pk / T


def merton_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    option_type: str = "call",
) -> float:
    """Merton (1976) jump-diffusion price with continuous dividend yield q."""
    if T <= 0.0:
        return _intrinsic(S, K, option_type)
    if lam <= 0.0:
        # No jumps -> exactly generalized Black-Scholes.
        return gbs_price(S, K, T, r, r - q, sigma, option_type)

    total = 0.0
    for weight, n, r_off in _merton_terms(T, lam, mu_j, sigma_j):
        sigma_n = math.sqrt(sigma * sigma + n * sigma_j * sigma_j / T)
        r_n = r + r_off
        total += weight * gbs_price(S, K, T, r_n, r_n - q, sigma_n, option_type)
    return total


def merton_delta(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    option_type: str = "call",
) -> float:
    """Merton delta -- the same Poisson-weighted sum, of GBS deltas.

    Valid because each term is a GBS price in S, and the weights, sigma_n, r_n
    and b_n are all independent of S, so d/dS passes straight through the sum.
    """
    if T <= 0.0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    if lam <= 0.0:
        return gbs_delta(S, K, T, r, r - q, sigma, option_type)

    total = 0.0
    for weight, n, r_off in _merton_terms(T, lam, mu_j, sigma_j):
        sigma_n = math.sqrt(sigma * sigma + n * sigma_j * sigma_j / T)
        r_n = r + r_off
        total += weight * gbs_delta(S, K, T, r_n, r_n - q, sigma_n, option_type)
    return total


# ---------------------------------------------------------------------------
# The adapter the simulator talks to
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PricingModel:
    """Uniform (price, delta) API over Black-Scholes and Merton.

    The simulator only ever calls .price() and .delta(); it never learns which
    model produced the numbers. That is exactly what lets two pricers be built
    from the same config -- one for the market maker's belief, one for the
    truth -- and disagree.

    Note the signature split: `sigma` is a CALL argument while r, q and the jump
    parameters are INSTANCE state. Deliberate -- it lets the MM plug in its own
    pricing_sigma while the truth pricer uses the real sigma, through an
    identical interface.
    """

    name: str  # "black_scholes" | "merton"
    r: float = 0.0
    q: float = 0.0
    lam: float = 0.0
    mu_j: float = 0.0
    sigma_j: float = 0.0

    def price(
        self, S: float, K: float, sigma: float, T: float, option_type: str = "call"
    ) -> float:
        if self.name == "merton":
            return merton_price(
                S, K, T, self.r, self.q, sigma, self.lam, self.mu_j, self.sigma_j, option_type
            )
        return gbs_price(S, K, T, self.r, self.r - self.q, sigma, option_type)

    def delta(
        self, S: float, K: float, sigma: float, T: float, option_type: str = "call"
    ) -> float:
        if self.name == "merton":
            return merton_delta(
                S, K, T, self.r, self.q, sigma, self.lam, self.mu_j, self.sigma_j, option_type
            )
        return gbs_delta(S, K, T, self.r, self.r - self.q, sigma, option_type)
