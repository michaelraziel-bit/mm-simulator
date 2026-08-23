"""Synthetic underlying path generation: GBM and Merton jump-diffusion.

Both processes are generated through ONE function, `log_increments`, which fills
an array of arbitrary shape. A single path is shape (n,); a Monte Carlo fan is
shape (n_paths, n). Sharing the implementation means the scalar and vectorized
code cannot drift apart.

Empirical (real-security) dynamics live in `empirical.py` and produce increments
with the same contract, so `path_from_increments` serves all four path models.

See architecture.md §4.2-§4.4.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class Dynamics:
    """Parameters of the TRUE data-generating process.

    Deliberately independent of the API schema so this module stays testable in
    isolation and the layering in §3.2 holds.
    """

    model: str  # "gbm" | "merton"
    mu: float = 0.05  # real-world drift (annual)
    sigma: float = 0.20  # diffusive volatility (annual)
    lam: float = 0.0  # jump intensity (jumps/year)
    jump_mean: float = 0.0  # mean of log jump size, mu_j
    jump_std: float = 0.0  # std of log jump size, sigma_j

    @property
    def jump_compensator(self) -> float:
        """k = E[e^Y] - 1, the mean proportional jump size."""
        return float(np.exp(self.jump_mean + 0.5 * self.jump_std**2) - 1.0)


def log_increments(
    dyn: Dynamics,
    shape: tuple[int, ...],
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw log-return increments of the given shape.

    GBM uses the EXACT log-Euler update (Ito applied to ln S), so there is no
    discretization bias -- which matters because the simulator runs coarse grids:

        log-move = (mu - sigma^2/2) dt + sigma sqrt(dt) Z

    Merton adds a compound-Poisson jump component and subtracts a compensator:

        log-move += J - lam * k * dt,   J ~ N(N*mu_j, N*sigma_j^2), N ~ Poisson(lam dt)

    The compensator is NOT cosmetic. Without it, adding jumps silently changes
    the drift and `mu` stops meaning what the control panel says. With it,
    E[S_t] = S_0 * exp(mu * t) exactly. See §4.4 -- and test_compensator, which
    catches a missing compensator, a wrong k, a variance-vs-stddev mix-up in the
    jump draw, and a sign error, all at once.

    RNG consumption order (fixed, for reproducibility): diffusion normals, then
    Poisson counts, then jump-size normals.
    """
    drift = (dyn.mu - 0.5 * dyn.sigma**2) * dt
    incr = drift + dyn.sigma * np.sqrt(dt) * rng.standard_normal(shape)

    if dyn.model == "merton" and dyn.lam > 0.0:
        k = dyn.jump_compensator
        n_jumps = rng.poisson(dyn.lam * dt, size=shape)
        # The sum of N iid N(mu_j, sigma_j^2) draws is N(N*mu_j, N*sigma_j^2), so
        # sample it in one shot. sqrt(n_jumps) is 0 wherever n_jumps == 0, so the
        # zero-jump cells fall out automatically -- no masking, no branching.
        jump = n_jumps * dyn.jump_mean + np.sqrt(n_jumps) * dyn.jump_std * rng.standard_normal(
            shape
        )
        incr = incr + jump - dyn.lam * k * dt

    return incr


def path_from_increments(S0: float, incr: np.ndarray) -> np.ndarray:
    """Turn log increments into a price path that starts at S0.

    Accepts (n,) -> returns (n+1,); accepts (n_paths, n) -> returns
    (n_paths, n+1). Used by every path model, synthetic and empirical alike.
    """
    if incr.ndim == 1:
        return S0 * np.exp(np.concatenate([[0.0], np.cumsum(incr)]))
    cum = np.cumsum(incr, axis=1)
    return S0 * np.exp(np.hstack([np.zeros((cum.shape[0], 1)), cum]))


def simulate_path(
    S0: float, dyn: Dynamics, n: int, dt: float, rng: np.random.Generator
) -> np.ndarray:
    """One price path of length n+1."""
    return path_from_increments(S0, log_increments(dyn, (n,), dt, rng))


def simulate_paths(
    S0: float, dyn: Dynamics, n: int, dt: float, n_paths: int, rng: np.random.Generator
) -> np.ndarray:
    """`n_paths` price paths, shape (n_paths, n+1). Fully vectorized."""
    return path_from_increments(S0, log_increments(dyn, (n_paths, n), dt, rng))
