"""Stage 5 milestones (architecture.md §15) and the §16 acceptance test."""

from __future__ import annotations

import math

import numpy as np
import pytest

from api.schemas import SimConfig
from engine.empirical import Fixture
from engine.simulator import run_simulation, simulate_return_distributions

SERIES = (
    "t S bid ask model_price truth_price truth_stderr contracts avg_edge "
    "realized_pnl edge_model edge_truth fills_buy fills_sell"
).split()


@pytest.fixture(scope="module")
def fixture() -> Fixture:
    return Fixture.load()


def _run(fixture, **kw):
    cfg = SimConfig(**kw)
    result, meta = run_simulation(cfg, fixture)
    return cfg, result, meta


ALL_MODES = [
    dict(path_model="gbm"),
    dict(path_model="merton", lam=4.0, jump_mean=-0.12, jump_std=0.18),
    dict(path_model="historical_bootstrap", security="SPY"),
    dict(path_model="historical_replay", security="SPY", start_date="2015-01-05"),
]
MODE_IDS = ["gbm", "merton", "bootstrap", "replay"]


# ---------------------------------------------------------------------------
# Structural invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS)
def test_arrays_are_aligned_and_finite(fixture, mode):
    cfg, res, _ = _run(fixture, n_steps=120, **mode)
    for name in SERIES:
        arr = np.asarray(res[name], dtype=float)
        assert arr.shape == (cfg.n_steps + 1,), name
        assert np.all(np.isfinite(arr)), name


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS)
def test_prices_and_quotes_are_coherent(fixture, mode):
    _, res, _ = _run(fixture, n_steps=120, **mode)
    S = np.asarray(res["S"])
    bid, ask, mid = (np.asarray(res[k]) for k in ("bid", "ask", "model_price"))
    assert np.all(S > 0)
    assert np.all(ask > bid)
    np.testing.assert_allclose(ask - mid, mid - bid, rtol=1e-12)
    np.testing.assert_allclose(ask - bid, 2 * 0.15, rtol=1e-12)
    assert np.all(np.asarray(res["truth_price"]) >= 0.0)


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS)
def test_edge_model_is_exactly_half_spread_per_contract(fixture, mode):
    """Exact by construction -- edge_model has no error bars. It is belief."""
    cfg, res, _ = _run(fixture, n_steps=120, **mode)
    s = res["summary"]
    assert s["final_edge_model"] == pytest.approx(
        s["total_contracts_traded"] * cfg.half_spread, rel=1e-12
    )
    # And it is monotone: every fill adds, none subtracts.
    assert np.all(np.diff(res["edge_model"]) >= 0.0)


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS)
def test_fill_bookkeeping(fixture, mode):
    _, res, _ = _run(fixture, n_steps=120, **mode)
    buy = np.asarray(res["fills_buy"])
    sell = np.asarray(res["fills_sell"])
    np.testing.assert_allclose(res["contracts"], buy + sell)
    assert np.all(np.diff(buy) >= 0) and np.all(np.diff(sell) >= 0)
    assert res["summary"]["total_contracts_traded"] == buy[-1] + sell[-1]


def test_state_is_recorded_at_the_top_of_the_tick(fixture):
    """result[i] must reflect trades through i-1, so index 0 is pristine."""
    _, res, _ = _run(fixture, n_steps=50, path_model="gbm")
    assert res["contracts"][0] == 0.0
    assert res["realized_pnl"][0] == 0.0
    assert res["edge_model"][0] == 0.0
    assert res["avg_edge"][0] == 0.0


def test_summary_scalars_are_consistent(fixture):
    _, res, _ = _run(fixture, n_steps=200, path_model="gbm")
    s = res["summary"]
    assert s["final_realized_pnl"] == pytest.approx(res["realized_pnl"][-1])
    assert s["model_vs_truth_gap"] == pytest.approx(
        s["final_edge_model"] - s["final_edge_truth"]
    )
    assert s["avg_realized_edge"] == pytest.approx(
        s["final_realized_pnl"] / s["total_contracts_traded"]
    )
    assert s["max_drawdown"] >= 0.0
    assert s["pnl_step_vol"] >= 0.0


# ---------------------------------------------------------------------------
# THE acceptance test
# ---------------------------------------------------------------------------


def test_expectancy_matched_over_40_seeds(fixture):
    """The acceptance test for the whole engine (§16.1).

    Matched models, busy market, ~18,000 contracts across 40 seeds. The mean
    realized edge per contract must land on the quoted half-spread. If this
    drifts, work backwards through the Stage 1-3 milestones.
    """
    edges, contracts = [], 0.0
    for seed in range(40):
        _, res, _ = _run(
            fixture, path_model="gbm", pricing_model="black_scholes",
            fill_intensity=0.9, hedge_steps=60, seed=seed,
        )
        edges.append(res["summary"]["avg_realized_edge"])
        contracts += res["summary"]["total_contracts_traded"]

    assert contracts > 15_000, "sample too small to resolve the half-spread"
    mean = float(np.mean(edges))
    stderr = float(np.std(edges, ddof=1) / math.sqrt(len(edges)))
    assert mean == pytest.approx(0.15, abs=max(3.5 * stderr, 0.015)), (mean, stderr)


def test_expectancy_matched_merton_over_seeds(fixture):
    """Right model in a jumpy world: the edge is restored."""
    edges = []
    for seed in range(40):
        _, res, _ = _run(
            fixture, path_model="merton", pricing_model="merton",
            lam=4.0, jump_mean=-0.12, jump_std=0.18,
            fill_intensity=0.9, hedge_steps=60, seed=seed,
        )
        edges.append(res["summary"]["avg_realized_edge"])
    mean = float(np.mean(edges))
    stderr = float(np.std(edges, ddof=1) / math.sqrt(len(edges)))
    assert mean == pytest.approx(0.15, abs=max(3.5 * stderr, 0.05)), (mean, stderr)


STEAMROLLER = dict(
    path_model="merton", pricing_model="black_scholes",
    lam=4.0, jump_mean=-0.12, jump_std=0.18,
)


def _sweep(fixture, n_seeds=40, **kw):
    edges, gaps, dds = [], [], []
    for seed in range(n_seeds):
        _, res, _ = _run(fixture, fill_intensity=0.5, hedge_steps=60, seed=seed, **kw)
        s = res["summary"]
        edges.append(s["avg_realized_edge"])
        gaps.append(s["model_vs_truth_gap"])
        dds.append(s["max_drawdown"])
    return np.array(edges), np.array(gaps), np.array(dds)


def test_balanced_flow_cancels_a_level_mispricing(fixture):
    """The finding that motivates `flow_skew`, pinned as a test.

    A pure level mispricing D = v_truth - v_model contributes +D to the gap on
    every SALE and -D on every PURCHASE. With balanced flow,

        gap = D * (n_sell - n_buy)

    which is mean-zero -- the desk loses on the contracts it sold too cheap and
    gains exactly as much on the ones it bought too cheap. So at flow_skew = 0 a
    Black-Scholes desk in a Merton world shows NO systematic edge loss, even
    though the ATM mispricing is ~30x the half-spread. Model risk is present
    entirely as VARIANCE.
    """
    edges, gaps, dds = _sweep(fixture, **STEAMROLLER, flow_skew=0.0)
    se_gap = gaps.std(ddof=1) / math.sqrt(len(gaps))
    se_edge = edges.std(ddof=1) / math.sqrt(len(edges))

    assert abs(gaps.mean()) < 3.0 * se_gap, "balanced flow must cancel the gap"
    assert edges.mean() > 0.15 - 3.0 * se_edge, "no systematic edge loss at skew=0"

    # But the risk is unmistakable.
    _, _, matched_dds = _sweep(fixture, path_model="gbm", pricing_model="black_scholes",
                               flow_skew=0.0)
    assert dds.mean() > 10.0 * matched_dds.mean()


def test_one_sided_flow_makes_model_risk_bite(fixture):
    """Skew the flow and the steamroller finally has teeth."""
    balanced, _, _ = _sweep(fixture, **STEAMROLLER, flow_skew=0.0)
    skewed, gaps, dds = _sweep(fixture, **STEAMROLLER, flow_skew=1.0)

    se = skewed.std(ddof=1) / math.sqrt(len(skewed))
    assert skewed.mean() < -0.5, "one-sided flow into a mispriced book must LOSE"
    assert skewed.mean() < balanced.mean() - 3.0 * se
    assert gaps.mean() > 50.0, "the desk now believes an edge it does not have"


def test_matched_model_is_immune_to_flow_skew(fixture):
    """With the right model there is no mispricing to be exposed to."""
    for skew in (0.0, 0.5, 1.0):
        edges, gaps, _ = _sweep(fixture, path_model="gbm", pricing_model="black_scholes",
                                flow_skew=skew)
        se = edges.std(ddof=1) / math.sqrt(len(edges))
        assert edges.mean() == pytest.approx(0.15, abs=max(3.5 * se, 0.015)), skew
        assert abs(gaps.mean()) < 1e-9


def test_right_model_survives_one_sided_flow(fixture):
    """The cleanest statement of the lesson.

    Same jumpy world, same fully one-sided flow. Wrong model: loses badly. Right
    model: still banks the spread.
    """
    wrong, _, _ = _sweep(fixture, **STEAMROLLER, flow_skew=1.0)
    right, gaps, _ = _sweep(
        fixture, path_model="merton", pricing_model="merton",
        lam=4.0, jump_mean=-0.12, jump_std=0.18, flow_skew=1.0,
    )
    se = right.std(ddof=1) / math.sqrt(len(right))
    assert right.mean() == pytest.approx(0.15, abs=max(3.5 * se, 0.05))
    assert right.mean() > wrong.mean() + 1.0
    assert abs(gaps.mean()) < 1e-9


def test_matched_models_have_no_mispricing_gap(fixture):
    """edge_model == edge_truth exactly when the pricers agree."""
    for mode in (
        dict(path_model="gbm", pricing_model="black_scholes"),
        dict(path_model="merton", pricing_model="merton", lam=3.0),
    ):
        _, res, _ = _run(fixture, n_steps=150, **mode)
        assert abs(res["summary"]["model_vs_truth_gap"]) < 1e-9
        assert res["summary"]["models_match"] is True


def test_mismatched_is_riskier_than_matched(fixture):
    """Averaged over seeds, the jumpy world blows out step-vol and drawdown."""
    def stats(**kw):
        vols, dds = [], []
        for seed in range(12):
            _, res, _ = _run(fixture, fill_intensity=0.9, seed=seed, **kw)
            vols.append(res["summary"]["pnl_step_vol"])
            dds.append(res["summary"]["max_drawdown"])
        return float(np.mean(vols)), float(np.mean(dds))

    m_vol, m_dd = stats(path_model="gbm", pricing_model="black_scholes")
    j_vol, j_dd = stats(
        path_model="merton", pricing_model="black_scholes",
        lam=4.0, jump_mean=-0.12, jump_std=0.18,
    )
    assert j_vol > 3.0 * m_vol
    assert j_dd > 3.0 * m_dd


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS)
def test_seed_determinism(fixture, mode):
    _, a, _ = _run(fixture, n_steps=80, seed=7, **mode)
    _, b, _ = _run(fixture, n_steps=80, seed=7, **mode)
    for name in SERIES:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.parametrize("mode", ALL_MODES, ids=MODE_IDS)
def test_different_seeds_differ(fixture, mode):
    _, a, _ = _run(fixture, n_steps=80, seed=7, **mode)
    _, b, _ = _run(fixture, n_steps=80, seed=8, **mode)
    assert not np.array_equal(a["realized_pnl"], b["realized_pnl"])


def test_replay_spine_is_seed_independent(fixture):
    """Documented quirk (§14): replay ignores the seed for the PATH.

    Same (security, start_date, n_steps) gives an identical price path whatever
    the seed. Fills still vary. Users who change the seed and see an unchanged
    chart are seeing correct behaviour.
    """
    kw = dict(path_model="historical_replay", security="AAPL",
              start_date="2018-03-01", n_steps=100)
    _, a, _ = _run(fixture, seed=1, **kw)
    _, b, _ = _run(fixture, seed=999, **kw)
    np.testing.assert_array_equal(a["S"], b["S"])
    assert not np.array_equal(a["realized_pnl"], b["realized_pnl"])


def test_spine_is_stable_across_hedge_steps(fixture):
    """Change one knob, look at the same market (§7)."""
    for mode in ALL_MODES:
        _, a, _ = _run(fixture, n_steps=80, seed=3, hedge_steps=10, **mode)
        _, b, _ = _run(fixture, n_steps=80, seed=3, hedge_steps=120, **mode)
        np.testing.assert_array_equal(a["S"], b["S"])


# ---------------------------------------------------------------------------
# Empirical specifics
# ---------------------------------------------------------------------------


def test_empirical_uses_the_grid_and_synthetic_uses_closed_form(fixture):
    _, _, m1 = _run(fixture, n_steps=60, path_model="gbm")
    _, _, m2 = _run(fixture, n_steps=60, path_model="historical_bootstrap", security="SPY")
    assert m1["truth_source"] == "closed_form"
    assert m2["truth_source"] == "grid_mc"


def test_empirical_reports_truth_uncertainty(fixture):
    """The truth has error bars in empirical mode. Say so."""
    _, res, _ = _run(fixture, n_steps=60, path_model="historical_bootstrap", security="SPY")
    assert res["summary"]["truth_grid_stderr"] > 0.0
    assert np.all(np.asarray(res["truth_stderr"]) > 0.0)

    _, syn, _ = _run(fixture, n_steps=60, path_model="gbm")
    assert syn["summary"]["truth_grid_stderr"] == 0.0
    assert np.all(np.asarray(syn["truth_stderr"]) == 0.0)


def test_grid_covers_even_a_33x_move(fixture):
    """GME/2020 rises 33x. A fixed +/-0.6 window would clamp 209 of 251 ticks."""
    _, res, meta = _run(
        fixture, path_model="historical_replay", security="GME",
        start_date="2020-11-02", n_steps=250,
    )
    S = np.asarray(res["S"])
    assert S.max() / S.min() > 20.0, "the squeeze should be in this window"
    assert meta["truth_out_of_range_ticks"] == 0
    # At the extreme the truth must be sane, not a clamped grid edge.
    i = int(np.argmax(S))
    assert res["truth_price"][i] == pytest.approx(res["model_price"][i], rel=0.15)


def test_empirical_is_never_reported_as_matched(fixture):
    """No closed-form pricer reproduces a real security. That is the point."""
    for pm in ("black_scholes", "merton"):
        _, res, _ = _run(
            fixture, n_steps=60, path_model="historical_bootstrap",
            security="NVDA", pricing_model=pm,
        )
        assert res["summary"]["models_match"] is False


def test_replay_near_series_end_falls_back_and_counts_it(fixture):
    """Contracts traded near the end have no full forward window (§14)."""
    src_len = len(fixture.returns("SPY"))
    start_idx = src_len - 140
    start_date = str(fixture.dates_by_ticker["SPY"][start_idx])[:10]
    _, res, meta = _run(
        fixture, path_model="historical_replay", security="SPY",
        start_date=start_date, n_steps=120, T=0.25,
    )
    assert meta["fallback_hedged_lives"] > 0
    assert res["summary"]["fallback_hedged_lives"] == meta["fallback_hedged_lives"]


def _realized_vol(res) -> float:
    lr = np.diff(np.log(res["S"]))
    return float(lr.std(ddof=1) * math.sqrt(252))


def test_vol_rescale_changes_the_path_scale(fixture):
    """`rescale` matches the sigma slider; `actual` keeps the security's own vol.

    Averaged over seeds: a single 250-day sample of GME has a wildly unstable
    sample standard deviation (daily excess kurtosis ~70), so one draw proves
    nothing about the unconditional vol.
    """
    kw = dict(path_model="historical_bootstrap", security="GME", n_steps=250)
    actual, rescaled = [], []
    for seed in range(24):
        _, a, _ = _run(fixture, vol_mode="actual", sigma=0.20, seed=seed, **kw)
        _, b, _ = _run(fixture, vol_mode="rescale", sigma=0.20, seed=seed, **kw)
        actual.append(_realized_vol(a))
        rescaled.append(_realized_vol(b))

    assert float(np.mean(actual)) > 3 * float(np.mean(rescaled))
    assert float(np.mean(rescaled)) == pytest.approx(0.20, rel=0.40)


def test_vol_rescale_preserves_shape(fixture):
    """Rescaling changes the LEVEL, not the tail shape -- that is its whole job."""
    kw = dict(path_model="historical_bootstrap", security="GME", n_steps=750, seed=11)
    _, actual, _ = _run(fixture, vol_mode="actual", sigma=0.20, **kw)
    _, rescaled, _ = _run(fixture, vol_mode="rescale", sigma=0.20, **kw)

    def excess_kurtosis(res):
        lr = np.diff(np.log(res["S"]))
        z = (lr - lr.mean()) / lr.std(ddof=1)
        return float((z**4).mean() - 3.0)

    assert excess_kurtosis(rescaled) == pytest.approx(excess_kurtosis(actual), rel=0.05)


def test_horizon_is_derived_in_empirical_modes(fixture):
    cfg = SimConfig(path_model="historical_bootstrap", security="SPY", n_steps=504)
    assert cfg.horizon == pytest.approx(2.0, rel=1e-9)
    res, _ = run_simulation(cfg, fixture)
    assert res["t"][-1] == pytest.approx(504 / 252, rel=1e-9)


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def test_distributions_shape_and_bins(fixture):
    cfg = SimConfig()
    out = simulate_return_distributions(cfg, fixture, n_paths=4_000, n_bins=70)
    assert set(out["models"]) == {"gbm", "merton"}
    assert len(out["edges"]) == 71
    for name, block in out["models"].items():
        assert len(block["counts"]) == 70, name
        assert sum(block["counts"]) > 0
        assert set(block["stats"]) >= {"mean", "std", "skew", "excess_kurtosis", "var_1pct"}
    assert len(out["sample_paths"]["gbm"]) == 8


def test_distributions_include_the_security_when_chosen(fixture):
    cfg = SimConfig(path_model="historical_bootstrap", security="GME")
    out = simulate_return_distributions(cfg, fixture, n_paths=4_000)
    assert "empirical" in out["models"]
    emp = out["models"]["empirical"]["stats"]
    gbm = out["models"]["gbm"]["stats"]
    assert emp["excess_kurtosis"] > gbm["excess_kurtosis"]


def test_distributions_ship_counts_not_raw_samples(fixture):
    """Raw samples would be megabytes of JSON to draw 70 bars (§10.3)."""
    out = simulate_return_distributions(SimConfig(), fixture, n_paths=60_000)
    assert "returns" not in out["models"]["gbm"]
    assert all(isinstance(c, int) for c in out["models"]["gbm"]["counts"])


def test_merton_distribution_is_fatter_than_gbm(fixture):
    cfg = SimConfig(lam=4.0, jump_mean=-0.12, jump_std=0.18)
    out = simulate_return_distributions(cfg, fixture, n_paths=40_000)
    g, m = out["models"]["gbm"]["stats"], out["models"]["merton"]["stats"]
    assert m["excess_kurtosis"] > g["excess_kurtosis"]
    assert m["var_1pct"] < g["var_1pct"]
