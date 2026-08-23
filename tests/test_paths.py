"""Stage 2 milestone (architecture.md §15): the compensator test, plus moments."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.paths import Dynamics, log_increments, path_from_increments, simulate_path, simulate_paths

GBM = Dynamics(model="gbm", mu=0.07, sigma=0.25)
MERTON = Dynamics(model="merton", mu=0.07, sigma=0.25, lam=4.0, jump_mean=-0.12, jump_std=0.18)


# ---------------------------------------------------------------------------
# THE test: E[S_T] = S_0 * exp(mu * T)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dyn", [GBM, MERTON], ids=["gbm", "merton"])
def test_compensator_preserves_drift(dyn):
    """The single most valuable test in the project.

    Catches a missing compensator, a wrong k, a variance-vs-stddev mix-up in the
    jump draw, and a sign error -- all at once.
    """
    S0, T, n, n_paths = 100.0, 1.0, 252, 400_000
    rng = np.random.default_rng(20260815)
    paths = simulate_paths(S0, dyn, n, T / n, n_paths, rng)
    terminal = paths[:, -1]

    expected = S0 * math.exp(dyn.mu * T)
    stderr = terminal.std(ddof=1) / math.sqrt(n_paths)
    assert abs(terminal.mean() - expected) < 4.0 * stderr


@pytest.mark.parametrize("lam", [0.5, 2.0, 8.0])
def test_compensator_holds_across_intensities(lam):
    """A wrong compensator scales with lam, so sweep it."""
    dyn = Dynamics("merton", mu=0.04, sigma=0.20, lam=lam, jump_mean=-0.10, jump_std=0.15)
    S0, T, n_paths = 100.0, 1.0, 300_000
    rng = np.random.default_rng(7)
    terminal = simulate_paths(S0, dyn, 252, T / 252, n_paths, rng)[:, -1]
    stderr = terminal.std(ddof=1) / math.sqrt(n_paths)
    assert abs(terminal.mean() - S0 * math.exp(dyn.mu * T)) < 4.0 * stderr


def test_adding_jumps_does_not_move_the_mean():
    """Negative control with teeth: same mu, jumps on vs off -> same E[S_T].

    Without the compensator the Merton mean would be inflated by exp(lam*k*T)
    (here ~4.4%, far outside the MC tolerance below), so this genuinely fails if
    the compensator is dropped.
    """
    S0, T, n, n_paths = 100.0, 1.0, 252, 400_000
    quiet = Dynamics("gbm", mu=MERTON.mu, sigma=MERTON.sigma)

    g = simulate_paths(S0, quiet, n, T / n, n_paths, np.random.default_rng(99))[:, -1]
    m = simulate_paths(S0, MERTON, n, T / n, n_paths, np.random.default_rng(99))[:, -1]

    uncompensated_bias = abs(math.exp(MERTON.lam * MERTON.jump_compensator * T) - 1.0)
    assert uncompensated_bias > 0.02, "jump params too mild for this control to bite"

    stderr = math.hypot(g.std(ddof=1), m.std(ddof=1)) / math.sqrt(n_paths)
    assert abs(m.mean() - g.mean()) < 4.0 * stderr


# ---------------------------------------------------------------------------
# GBM distributional moments against closed form
# ---------------------------------------------------------------------------


def test_gbm_terminal_is_lognormal():
    S0, T, n_paths = 100.0, 0.5, 300_000
    dyn = Dynamics("gbm", mu=0.05, sigma=0.30)
    rng = np.random.default_rng(11)
    terminal = simulate_paths(S0, dyn, 126, T / 126, n_paths, rng)[:, -1]

    log_ret = np.log(terminal / S0)
    assert log_ret.mean() == pytest.approx((dyn.mu - 0.5 * dyn.sigma**2) * T, abs=0.004)
    assert log_ret.std(ddof=1) == pytest.approx(dyn.sigma * math.sqrt(T), rel=0.01)
    # Log-returns are exactly normal: no skew, no excess kurtosis.
    z = (log_ret - log_ret.mean()) / log_ret.std(ddof=1)
    assert abs((z**3).mean()) < 0.02
    assert abs((z**4).mean() - 3.0) < 0.05


def test_gbm_simple_return_moments_match_analytic():
    """The §15 Stage 6 milestone values: skew 0.3018, excess kurtosis 0.1623."""
    S0, T, sigma, n_paths = 100.0, 0.25, 0.20, 500_000
    dyn = Dynamics("gbm", mu=0.05, sigma=sigma)
    rng = np.random.default_rng(3)
    terminal = simulate_paths(S0, dyn, 63, T / 63, n_paths, rng)[:, -1]
    ret = terminal / S0 - 1.0

    z = (ret - ret.mean()) / ret.std(ddof=1)
    v = sigma * sigma * T
    analytic_skew = (math.exp(v) + 2.0) * math.sqrt(math.exp(v) - 1.0)
    analytic_kurt = math.exp(4 * v) + 2 * math.exp(3 * v) + 3 * math.exp(2 * v) - 6.0

    assert (z**3).mean() == pytest.approx(analytic_skew, abs=0.02)
    assert (z**4).mean() - 3.0 == pytest.approx(analytic_kurt, abs=0.05)


# ---------------------------------------------------------------------------
# Merton fattens the tail relative to GBM at the same sigma
# ---------------------------------------------------------------------------


def test_merton_log_return_moments_match_cumulants():
    """Check against the exact cumulants, not an arbitrary threshold.

    The log return over [0,T] is a normal plus a compound Poisson sum. Cumulants
    of a compound Poisson are lam*T times the RAW moments of the jump size, so:

        kappa_2 = sigma^2 T + lam T (mu_j^2 + sigma_j^2)
        kappa_3 = lam T (mu_j^3 + 3 mu_j sigma_j^2)
        kappa_4 = lam T (mu_j^4 + 6 mu_j^2 sigma_j^2 + 3 sigma_j^4)

        skew   = kappa_3 / kappa_2^{3/2}
        exkurt = kappa_4 / kappa_2^2

    For MERTON at T=0.25 that is skew = -0.8585, excess kurtosis = 1.5797.
    """
    S0, T, n, n_paths = 100.0, 0.25, 63, 400_000
    dyn = MERTON
    rng = np.random.default_rng(5)
    log_ret = np.log(simulate_paths(S0, dyn, n, T / n, n_paths, rng)[:, -1] / S0)

    lam_T = dyn.lam * T
    mj, sj = dyn.jump_mean, dyn.jump_std
    k2 = dyn.sigma**2 * T + lam_T * (mj**2 + sj**2)
    k3 = lam_T * (mj**3 + 3 * mj * sj**2)
    k4 = lam_T * (mj**4 + 6 * mj**2 * sj**2 + 3 * sj**4)

    z = (log_ret - log_ret.mean()) / log_ret.std(ddof=1)
    assert log_ret.std(ddof=1) == pytest.approx(math.sqrt(k2), rel=0.01)
    assert (z**3).mean() == pytest.approx(k3 / k2**1.5, abs=0.05)
    assert (z**4).mean() - 3.0 == pytest.approx(k4 / k2**2, abs=0.12)


def test_merton_has_fatter_left_tail_than_gbm():
    """Directionally: negative jumps add left skew, kurtosis, and tail risk."""
    S0, T, n, n_paths = 100.0, 0.25, 63, 200_000
    rng = np.random.default_rng(5)
    g = np.log(simulate_paths(S0, GBM, n, T / n, n_paths, rng)[:, -1] / S0)
    m = np.log(simulate_paths(S0, MERTON, n, T / n, n_paths, rng)[:, -1] / S0)

    def moments(x):
        z = (x - x.mean()) / x.std(ddof=1)
        return (z**3).mean(), (z**4).mean() - 3.0

    g_skew, g_kurt = moments(g)
    m_skew, m_kurt = moments(m)

    assert m_skew < g_skew - 0.5, "negative jumps must add left skew"
    assert m_kurt > g_kurt + 1.0, "jumps must add excess kurtosis"
    assert np.percentile(m, 1.0) < np.percentile(g, 1.0), "deeper 1% VaR"


def test_merton_with_zero_intensity_is_gbm():
    """Same seed, lam=0 -> identical draws, because no Poisson/jump normals fire."""
    dyn_gbm = Dynamics("gbm", mu=0.05, sigma=0.2)
    dyn_no_jump = Dynamics("merton", mu=0.05, sigma=0.2, lam=0.0, jump_mean=-0.1, jump_std=0.2)
    a = simulate_path(100.0, dyn_gbm, 100, 1 / 252, np.random.default_rng(1))
    b = simulate_path(100.0, dyn_no_jump, 100, 1 / 252, np.random.default_rng(1))
    np.testing.assert_allclose(a, b, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# Shapes, determinism, plumbing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dyn", [GBM, MERTON], ids=["gbm", "merton"])
def test_shapes_and_start_value(dyn):
    p1 = simulate_path(100.0, dyn, 250, 1 / 252, np.random.default_rng(0))
    assert p1.shape == (251,)
    assert p1[0] == 100.0
    assert np.all(np.isfinite(p1)) and np.all(p1 > 0.0)

    pn = simulate_paths(100.0, dyn, 250, 1 / 252, 32, np.random.default_rng(0))
    assert pn.shape == (32, 251)
    assert np.all(pn[:, 0] == 100.0)
    assert np.all(np.isfinite(pn)) and np.all(pn > 0.0)


@pytest.mark.parametrize("dyn", [GBM, MERTON], ids=["gbm", "merton"])
def test_seed_determinism(dyn):
    a = simulate_path(100.0, dyn, 200, 1 / 252, np.random.default_rng(42))
    b = simulate_path(100.0, dyn, 200, 1 / 252, np.random.default_rng(42))
    c = simulate_path(100.0, dyn, 200, 1 / 252, np.random.default_rng(43))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_path_from_increments_roundtrip():
    incr = np.array([0.01, -0.02, 0.005])
    path = path_from_increments(50.0, incr)
    assert path.shape == (4,)
    assert path[0] == 50.0
    np.testing.assert_allclose(np.diff(np.log(path)), incr, rtol=1e-12)


def test_log_increments_shape_agnostic():
    rng = np.random.default_rng(0)
    assert log_increments(MERTON, (10,), 1 / 252, rng).shape == (10,)
    assert log_increments(MERTON, (5, 10), 1 / 252, rng).shape == (5, 10)


def test_jump_compensator_value():
    dyn = Dynamics("merton", jump_mean=-0.05, jump_std=0.10)
    assert dyn.jump_compensator == pytest.approx(math.exp(-0.05 + 0.005) - 1.0, rel=1e-12)
