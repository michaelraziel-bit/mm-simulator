"""Stage 4 milestones (architecture.md §15): fixture, bootstrap, risk-neutral grid."""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.empirical import (
    DT,
    TRADING_DAYS,
    Fixture,
    FixtureError,
    bootstrap_indices,
    bootstrap_returns,
    build_truth_grid,
    replay_increments,
    risk_neutralize,
    scale_to_vol,
)
from engine.pricing import gbs_price

EXPECTED_TICKERS = {"SPY", "QQQ", "IWM", "AAPL", "NVDA", "TSLA", "META", "GME", "GLD", "TLT"}


@pytest.fixture(scope="module")
def fixture() -> Fixture:
    return Fixture.load()


# ---------------------------------------------------------------------------
# Fixture round-trip
# ---------------------------------------------------------------------------


def test_fixture_has_expected_tickers(fixture):
    assert set(fixture.tickers) == EXPECTED_TICKERS


def test_fixture_series_are_sane(fixture):
    for ticker in fixture.tickers:
        r = fixture.returns(ticker)
        assert r.ndim == 1 and len(r) > 250, ticker
        assert np.all(np.isfinite(r)), ticker
        assert r.dtype == np.float64, ticker
        # Daily log returns: nothing should exceed +/-100% in a day.
        assert np.abs(r).max() < 1.0, ticker


def test_fixture_metadata_matches_data(fixture):
    """securities.json counts must agree with the parquet."""
    described = fixture.describe()
    assert set(described) == EXPECTED_TICKERS
    for ticker, rec in described.items():
        assert rec["n_days"] == len(fixture.returns(ticker))
        assert rec["ann_vol"] == pytest.approx(fixture.ann_vol(ticker), abs=1e-4)


def test_dates_are_sorted_and_unique(fixture):
    for ticker in fixture.tickers:
        d = fixture.dates_by_ticker[ticker]
        assert len(d) == len(fixture.returns(ticker))
        assert np.all(np.diff(d.astype("datetime64[D]")).astype(int) > 0), ticker


def test_tail_diversity_is_real(fixture):
    """The universe was picked so model risk VARIES. Confirm it actually does."""
    vols = {t: fixture.ann_vol(t) for t in fixture.tickers}
    assert vols["GME"] > 3 * vols["TLT"], "universe must span a wide vol range"
    assert vols["TLT"] < 0.25 and vols["GME"] > 0.5

    def excess_kurt(t):
        r = fixture.returns(t)
        z = (r - r.mean()) / r.std(ddof=1)
        return float((z**4).mean() - 3.0)

    # GME's January 2021 squeeze is inside the window and dwarfs everything.
    assert excess_kurt("GME") > 3 * excess_kurt("TLT")
    assert excess_kurt("GME") > 20.0


def test_dividend_yields_are_recorded(fixture):
    """TLT must carry a meaningful q -- it is what exercises the carry term."""
    assert fixture.div_yield("TLT") > 0.02
    assert fixture.div_yield("TSLA") == 0.0
    for t in fixture.tickers:
        assert 0.0 <= fixture.div_yield(t) < 0.25


def test_unknown_ticker_raises_helpfully(fixture):
    with pytest.raises(FixtureError, match="unknown security"):
        fixture.returns("NOPE")


# ---------------------------------------------------------------------------
# THE martingale check on the risk-neutral transform
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ticker", ["SPY", "NVDA", "GME", "TLT"])
@pytest.mark.parametrize("r,q", [(0.03, 0.0), (0.05, 0.02), (0.0, 0.047)])
def test_risk_neutral_transform_is_an_exact_martingale(fixture, ticker, r, q):
    """E[exp(x_hat)] = exp((r-q)dt) EXACTLY -- this is an algebraic identity."""
    rn = risk_neutralize(fixture.returns(ticker), r, q, DT)
    assert float(np.mean(np.exp(rn))) == pytest.approx(math.exp((r - q) * DT), rel=1e-13)


def test_risk_neutralize_preserves_higher_moments(fixture):
    """Only the mean moves. Skew, kurtosis and vol must survive untouched."""
    src = fixture.returns("NVDA")
    rn = risk_neutralize(src, 0.04, 0.01, DT)

    def moments(x):
        z = (x - x.mean()) / x.std(ddof=1)
        return x.std(ddof=1), (z**3).mean(), (z**4).mean()

    a, b = moments(src), moments(rn)
    assert a[0] == pytest.approx(b[0], rel=1e-12)
    assert a[1] == pytest.approx(b[1], rel=1e-10)
    assert a[2] == pytest.approx(b[2], rel=1e-10)


# ---------------------------------------------------------------------------
# Bootstrap: blocks preserve clustering, IID destroys it
# ---------------------------------------------------------------------------


def _acf1_squared(x: np.ndarray) -> float:
    """Lag-1 autocorrelation of SQUARED returns -- the clustering signature."""
    s = x**2
    s = s - s.mean()
    return float((s[:-1] * s[1:]).mean() / (s * s).mean())


def test_source_data_has_volatility_clustering(fixture):
    """Precondition: the real series must cluster, or the tests below are vacuous."""
    for ticker in ("SPY", "NVDA", "GME"):
        assert _acf1_squared(fixture.returns(ticker)) > 0.05, ticker


def test_block_bootstrap_preserves_clustering(fixture):
    src = fixture.returns("SPY")
    rng = np.random.default_rng(0)
    drawn = bootstrap_returns(src, (400, 2000), block_len=20.0, rng=rng)
    acf = float(np.mean([_acf1_squared(row) for row in drawn]))
    assert acf > 0.05, "20-day blocks must carry clustering through"


def test_iid_bootstrap_destroys_clustering(fixture):
    """The negative control. block_len=1 is the IID bootstrap and must FAIL to
    preserve clustering -- otherwise the test above proves nothing."""
    src = fixture.returns("SPY")
    rng = np.random.default_rng(0)
    drawn = bootstrap_returns(src, (400, 2000), block_len=1.0, rng=rng)
    acf = float(np.mean([_acf1_squared(row) for row in drawn]))
    assert abs(acf) < 0.02, "IID resampling must wash clustering out"


def test_bootstrap_preserves_the_marginal_distribution(fixture):
    """Both block sizes keep the fat tails -- only the ORDERING changes."""
    src = fixture.returns("NVDA")
    rng = np.random.default_rng(1)
    for block_len in (1.0, 20.0):
        drawn = bootstrap_returns(src, (200, 3000), block_len, rng).ravel()
        assert drawn.mean() == pytest.approx(src.mean(), abs=3e-4)
        assert drawn.std(ddof=1) == pytest.approx(src.std(ddof=1), rel=0.05)
        z = (drawn - drawn.mean()) / drawn.std(ddof=1)
        src_z = (src - src.mean()) / src.std(ddof=1)
        assert (z**4).mean() == pytest.approx((src_z**4).mean(), rel=0.35)


def test_bootstrap_indices_are_in_range_and_shaped(fixture):
    m = len(fixture.returns("SPY"))
    idx = bootstrap_indices(m, (50, 63), 20.0, np.random.default_rng(2))
    assert idx.shape == (50, 63)
    assert idx.min() >= 0 and idx.max() < m


def test_bootstrap_block_length_controls_run_length():
    """Mean run of consecutive indices should track block_len."""
    source = np.arange(5000, dtype=float)
    for block_len in (1.0, 10.0, 50.0):
        idx = bootstrap_indices(5000, (300, 400), block_len, np.random.default_rng(3))
        # A "continuation" is a step of exactly +1 (mod wraparound).
        cont = (np.diff(idx, axis=1) == 1).mean()
        expected = 1.0 - 1.0 / max(block_len, 1.0)
        assert cont == pytest.approx(expected, abs=0.05), block_len


def test_bootstrap_is_seed_deterministic(fixture):
    src = fixture.returns("SPY")
    a = bootstrap_returns(src, (10, 50), 20.0, np.random.default_rng(7))
    b = bootstrap_returns(src, (10, 50), 20.0, np.random.default_rng(7))
    c = bootstrap_returns(src, (10, 50), 20.0, np.random.default_rng(8))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


# ---------------------------------------------------------------------------
# THE grid test: feed it normals, get Black-Scholes back
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_truth_grid_recovers_black_scholes(option_type):
    """Validates the ENTIRE grid pipeline against a known answer.

    Replace the empirical returns with synthetic iid normals of matching
    variance; the risk-neutralized bootstrap then samples a log-normal, so the
    grid must reproduce Black-Scholes across the moneyness range.
    """
    sigma, T, r, q, K = 0.25, 0.25, 0.03, 0.01, 100.0
    daily_sd = sigma * math.sqrt(DT)
    source = np.random.default_rng(0).normal(0.0004, daily_sd, 60_000)

    grid = build_truth_grid(
        source, T, r, q, option_type,
        block_len=1.0,  # iid: the synthetic source has no clustering to keep
        rng=np.random.default_rng(1),
        n_paths=200_000,
    )

    for x in (-0.30, -0.15, 0.0, 0.15, 0.30):
        S = K * math.exp(x)
        got = grid.value(S, K)
        want = gbs_price(S, K, T, r, r - q, sigma, option_type)
        se = grid.stderr(S, K)
        assert abs(got - want) < max(4.0 * se, 0.02), f"x={x}: {got:.4f} vs {want:.4f}"


def test_truth_grid_is_monotone_in_moneyness(fixture):
    grid = build_truth_grid(
        fixture.returns("SPY"), 0.25, 0.03, 0.012, "call",
        block_len=20.0, rng=np.random.default_rng(4), n_paths=40_000,
    )
    assert np.all(grid.values >= 0.0)
    assert np.all(np.diff(grid.values) >= 0.0), "call value must be non-decreasing in S"

    # Strictly increasing wherever Monte Carlo can actually resolve the value.
    # In the deep left tail NO path finishes in the money, so the estimate is
    # EXACTLY zero -- see test_truth_grid_is_exactly_zero_in_the_deep_tail.
    resolvable = grid.values > 1e-6
    assert np.all(np.diff(grid.values[resolvable]) > 0)
    assert resolvable.sum() > len(grid.values) // 2, "grid should resolve most knots"


def test_truth_grid_is_exactly_zero_in_the_deep_tail(fixture):
    """A documented limitation of the MC truth: it floors at zero, BS does not.

    Closed-form Black-Scholes returns a tiny positive value arbitrarily far OTM.
    A finite Monte Carlo returns exactly 0.0 once no sampled path finishes in the
    money. So `edge_truth` is biased for contracts far from the strike -- which is
    why the engine flags out-of-range ticks rather than trusting the grid there.
    """
    grid = build_truth_grid(
        fixture.returns("TLT"), 0.25, 0.03, 0.0, "call",
        block_len=20.0, rng=np.random.default_rng(4), n_paths=20_000,
    )
    assert grid.values[0] == 0.0, "deep OTM MC estimate collapses to exactly zero"
    assert gbs_price(100.0 * math.exp(grid.xs[0]), 100.0, 0.25, 0.03, 0.03, 0.15, "call") > 0.0


def test_truth_grid_scales_with_strike(fixture):
    """Values are per unit strike, so one grid serves every K."""
    grid = build_truth_grid(
        fixture.returns("SPY"), 0.25, 0.03, 0.0, "call",
        block_len=20.0, rng=np.random.default_rng(5), n_paths=20_000,
    )
    assert grid.value(200.0, 200.0) == pytest.approx(2.0 * grid.value(100.0, 100.0), rel=1e-9)


def test_truth_grid_reports_range(fixture):
    grid = build_truth_grid(
        fixture.returns("SPY"), 0.25, 0.03, 0.0, "call",
        block_len=20.0, rng=np.random.default_rng(6), n_paths=10_000,
    )
    assert grid.in_range(100.0, 100.0)
    assert grid.in_range(140.0, 100.0)          # ln(1.4) = 0.336
    assert not grid.in_range(200.0, 100.0)      # ln(2.0) = 0.693 > x_max
    assert grid.mean_stderr > 0.0


def test_empirical_tails_produce_a_volatility_smile(fixture):
    """Fat tails at MATCHED vol raise the wings and LOWER the at-the-money.

    Rescale GME and TLT to the same annualized vol so the only difference is
    SHAPE (§5.7 rescale mode). At matched terminal variance, GME's excess
    kurtosis of ~11 moves probability mass out of the shoulders and into both the
    centre and the far tails. Measured at T=0.25, 30 vol:

        S/K     BS(30v)      TLT      GME
        0.75     0.1551   0.1949   0.7114     <- GME wing 3.6x TLT, 4.6x BS
        1.00     6.3372   5.6314   5.0721     <- GME ATM *below* TLT, 0.80x BS

    That is a volatility smile emerging from real data, and it is why a
    Black-Scholes desk is mispriced in BOTH directions at once: too cheap on the
    wings, too rich at the money. Naively expecting "fat tails => everything
    costs more" is wrong.
    """
    target_vol, K = 0.30, 100.0
    grids = {
        t: build_truth_grid(
            scale_to_vol(fixture.returns(t), target_vol), 0.25, 0.03, 0.0, "call",
            block_len=20.0, rng=np.random.default_rng(9), n_paths=200_000,
        )
        for t in ("TLT", "GME")
    }

    def se(t, S):
        return grids[t].stderr(S, K)

    wing = K * 0.75
    assert grids["GME"].value(wing, K) > 2.0 * grids["TLT"].value(wing, K), "fat tail must bid up the wing"
    atm_gap = grids["TLT"].value(K, K) - grids["GME"].value(K, K)
    assert atm_gap > 2 * max(se("GME", K), se("TLT", K)), "kurtosis must cheapen the ATM"

    # Against flat-vol Black-Scholes at the SAME vol: wings rich, ATM cheap.
    bs_wing = gbs_price(wing, K, 0.25, 0.03, 0.03, target_vol, "call")
    bs_atm = gbs_price(K, K, 0.25, 0.03, 0.03, target_vol, "call")
    assert grids["GME"].value(wing, K) > 2.0 * bs_wing, "empirical wing rich to flat-vol BS"
    assert grids["GME"].value(K, K) < bs_atm, "empirical ATM cheap to flat-vol BS"


# ---------------------------------------------------------------------------
# Replay windows and vol rescaling
# ---------------------------------------------------------------------------


def test_replay_returns_the_actual_window(fixture):
    src = fixture.returns("SPY")
    got = replay_increments(src, 100, 50)
    np.testing.assert_array_equal(got, src[100:150])


def test_replay_overrun_raises_rather_than_truncating(fixture):
    src = fixture.returns("SPY")
    with pytest.raises(FixtureError, match="remain in the series"):
        replay_increments(src, len(src) - 10, 50)


def test_index_of_finds_dates(fixture):
    i = fixture.index_of("GME", "2020-11-02")
    d = fixture.dates_by_ticker["GME"][i]
    assert str(d)[:7] == "2020-11"
    assert fixture.index_of("SPY", "2006-01-01") == 0


def test_index_of_past_end_raises(fixture):
    with pytest.raises(FixtureError, match="after the last observation"):
        fixture.index_of("SPY", "2099-01-01")


@pytest.mark.parametrize("target", [0.15, 0.30, 0.80])
def test_scale_to_vol_hits_the_target_and_keeps_shape(fixture, target):
    src = fixture.returns("NVDA")
    scaled = scale_to_vol(src, target)
    assert scaled.std(ddof=1) * math.sqrt(TRADING_DAYS) == pytest.approx(target, rel=1e-12)

    def standardized_moments(x):
        z = (x - x.mean()) / x.std(ddof=1)
        return (z**3).mean(), (z**4).mean()

    a, b = standardized_moments(src), standardized_moments(scaled)
    assert a[0] == pytest.approx(b[0], rel=1e-10)
    assert a[1] == pytest.approx(b[1], rel=1e-10)
