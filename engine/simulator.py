"""The tick-by-tick market-making simulation.

Every tick the market maker quotes a FRESH option at constant maturity T -- it is
not aging one contract toward expiry -- and every fill is realized on the spot by
simulating that option's delta-hedged life to expiry under the TRUE process.

Those two design decisions (architecture.md §1.4) are load-bearing: the first
keeps the desk's risk profile stationary so the P/L story is about pricing edge
rather than theta decay, and the second isolates the per-contract edge instead of
burying it under one big directional bet.

Three cumulative P/L curves come out, and the whole pedagogy is in their gaps:

    realized_pnl - actual stochastic cash. The equity curve.
    edge_model   - what the MM BELIEVES it banks. Exactly half_spread per fill.
    edge_truth   - the genuine expected edge, against the true fair value.

    edge_model - edge_truth  = systematic mispricing
    realized   - edge_truth  = hedging and jump noise
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import numpy as np

from engine.empirical import (
    DT,
    TRADING_DAYS,
    Fixture,
    FixtureError,
    TruthGrid,
    bootstrap_returns,
    build_truth_grid,
    grid_bounds_for,
    replay_increments,
    scale_to_vol,
)
from engine.hedging import realize_trade_pnl
from engine.paths import Dynamics, log_increments, path_from_increments
from engine.pricing import PricingModel

EMPIRICAL_MODELS = ("historical_replay", "historical_bootstrap")


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SimResult:
    """Time series from one run. Every array has length n_steps + 1.

    Names say what the arrays hold. The upstream original called these
    `inventory`, `hedge`, `mtm_model` and `mtm_truth` -- none of which described
    their contents (there is no inventory, `hedge` was an edge average, and
    nothing is marked to market).
    """

    t: list[float] = field(default_factory=list)
    S: list[float] = field(default_factory=list)
    bid: list[float] = field(default_factory=list)
    ask: list[float] = field(default_factory=list)
    model_price: list[float] = field(default_factory=list)
    truth_price: list[float] = field(default_factory=list)
    truth_stderr: list[float] = field(default_factory=list)
    contracts: list[float] = field(default_factory=list)
    avg_edge: list[float] = field(default_factory=list)
    realized_pnl: list[float] = field(default_factory=list)
    edge_model: list[float] = field(default_factory=list)
    edge_truth: list[float] = field(default_factory=list)
    fills_buy: list[float] = field(default_factory=list)
    fills_sell: list[float] = field(default_factory=list)

    # One record per trade, for the fill blotter. NOT length n_steps+1 -- this is
    # an event log, not a time series: {"i": tick, "side": "BUY"|"SELL",
    # "px": premium, "pnl": realized P/L of that contract's hedged life}.
    fills: list[dict[str, Any]] = field(default_factory=list)

    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Pricers
# ---------------------------------------------------------------------------


def _mm_pricer(cfg) -> PricingModel:
    """The pricer the MM quotes and hedges with -- its belief."""
    if cfg.pricing_model == "merton":
        return PricingModel(
            "merton", r=cfg.r, q=cfg.q, lam=cfg.lam, mu_j=cfg.jump_mean, sigma_j=cfg.jump_std
        )
    return PricingModel("black_scholes", r=cfg.r, q=cfg.q)


def _truth_pricer(cfg) -> PricingModel | None:
    """The truth. Closed form for synthetic modes; None -> use the MC grid.

    Note both branches read the SAME jump parameters, so a Merton-pricing MM has
    perfect parameter knowledge: "right model" here means "right model AND right
    calibration" (§14).
    """
    if cfg.path_model == "merton":
        return PricingModel(
            "merton", r=cfg.r, q=cfg.q, lam=cfg.lam, mu_j=cfg.jump_mean, sigma_j=cfg.jump_std
        )
    if cfg.path_model == "gbm":
        return PricingModel("black_scholes", r=cfg.r, q=cfg.q)
    return None


# ---------------------------------------------------------------------------
# Path sources
# ---------------------------------------------------------------------------


@dataclass
class _PathPlan:
    """Everything needed to produce a spine and per-trade option lives.

    Built once per run so the tick loop does no branching on path_model.
    """

    spine: np.ndarray  # length n_steps + 1
    dt: float
    draw_life: Callable[[float, np.random.Generator], np.ndarray]
    truth_grid: TruthGrid | None = None
    life_steps: int = 0
    # Mutable counters the life-drawing closure writes into: the current tick
    # (replay needs it to locate the contract's forward window) and how many
    # lives had to fall back to a bootstrap draw near the end of the series.
    state: dict[str, int] = field(default_factory=lambda: {"tick": 0, "fallbacks": 0})


def _synthetic_plan(cfg, rng: np.random.Generator) -> _PathPlan:
    dyn = Dynamics(
        model=cfg.path_model,
        mu=cfg.mu,
        sigma=cfg.sigma,
        lam=cfg.lam,
        jump_mean=cfg.jump_mean,
        jump_std=cfg.jump_std,
    )
    dt = cfg.horizon / cfg.n_steps
    spine = path_from_increments(cfg.S0, log_increments(dyn, (cfg.n_steps,), dt, rng))

    m = int(cfg.hedge_steps)
    dth = cfg.T / m

    def draw_life(S_start: float, r: np.random.Generator) -> np.ndarray:
        return path_from_increments(S_start, log_increments(dyn, (m,), dth, r))

    return _PathPlan(spine=spine, dt=dt, draw_life=draw_life, life_steps=m)


def _empirical_plan(cfg, fixture: Fixture, rng: np.random.Generator) -> _PathPlan:
    """Real-security dynamics.

    The fixture is DAILY, so the grid is pinned to trading days: n_steps counts
    trading days and horizon is derived (§5.5). The option's life spans
    round(T*252) days and `hedge_steps` selects a rebalancing STRIDE rather than
    an arbitrary grid.
    """
    source = fixture.returns(cfg.security)
    if cfg.vol_mode == "rescale":
        source = scale_to_vol(source, cfg.sigma)

    n_days = max(1, round(cfg.T * TRADING_DAYS))
    stride = max(1, round(n_days / max(1, int(cfg.hedge_steps))))
    rebalances = max(1, n_days // stride)

    state: dict[str, int] = {"tick": 0, "fallbacks": 0}

    if cfg.path_model == "historical_replay":
        start = fixture.index_of(cfg.security, cfg.start_date)
        spine_incr = replay_increments(source, start, cfg.n_steps)

        def draw_life(S_start: float, r: np.random.Generator) -> np.ndarray:
            # Prefer the ACTUAL subsequent window -- a contract traded at tick i
            # really did live through source[start+i : start+i+n_days]. Near the
            # end of the series there is no full window, so fall back to a
            # bootstrap draw and COUNT it: a run where 40% of fills were
            # fallback-hedged is telling a different story than the user thinks.
            begin = start + state["tick"]
            if begin + n_days <= len(source):
                daily = source[begin : begin + n_days]
            else:
                state["fallbacks"] += 1
                daily = bootstrap_returns(source, (1, n_days), cfg.block_len, r)[0]
            return _stride_path(S_start, daily, stride)

    else:
        spine_incr = bootstrap_returns(source, (1, cfg.n_steps), cfg.block_len, rng)[0]

        def draw_life(S_start: float, r: np.random.Generator) -> np.ndarray:
            daily = bootstrap_returns(source, (1, n_days), cfg.block_len, r)[0]
            return _stride_path(S_start, daily, stride)

    spine = path_from_increments(cfg.S0, spine_incr)

    # SPINE FIRST, then the grid sized to cover it. Two reasons, in order of
    # importance:
    #   1. A fixed +/-0.6 window is useless for a path that moves a lot. The
    #      GME/2020 replay rises 33x, which would leave 209 of 251 ticks clamped
    #      to the grid edge -- a truth value of ~86 against a model price of
    #      ~3220. Sizing to the path is the only correct answer.
    #   2. Drawing the spine first is what makes it INDEPENDENT of grid
    #      parameters: changing n_paths or knot count now perturbs the grid and
    #      the fills, but never the plotted underlying (§7).
    x_lo, x_hi = grid_bounds_for(spine, cfg.K)
    grid = build_truth_grid(
        source, cfg.T, cfg.r, cfg.q, cfg.option_type, cfg.block_len, rng,
        x_lo=x_lo, x_hi=x_hi,
    )

    return _PathPlan(
        spine=spine,
        dt=DT,
        draw_life=draw_life,
        truth_grid=grid,
        life_steps=rebalances,
        state=state,
    )


def _stride_path(S_start: float, daily: np.ndarray, stride: int) -> np.ndarray:
    """Aggregate daily returns into `stride`-day rebalancing steps.

    Sums log returns within each stride so no path information is lost -- the
    hedge simply rebalances less often than the underlying moves, which is
    exactly what a desk rebalancing every k days experiences.
    """
    n = len(daily)
    usable = (n // stride) * stride
    if usable == 0:
        blocks = np.array([daily.sum()])
    else:
        blocks = daily[:usable].reshape(-1, stride).sum(axis=1)
        if usable < n:  # fold the remainder into the last step
            blocks[-1] += daily[usable:].sum()
    return path_from_increments(S_start, blocks)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run_simulation(cfg, fixture: Fixture | None = None) -> tuple[dict, dict]:
    """Run one simulation. Returns (result_dict, meta)."""
    rng = np.random.default_rng(cfg.seed)
    empirical = cfg.path_model in EMPIRICAL_MODELS

    if empirical:
        if fixture is None:
            raise FixtureError("empirical path models need the bundled fixture")
        plan = _empirical_plan(cfg, fixture, rng)
    else:
        plan = _synthetic_plan(cfg, rng)

    mm = _mm_pricer(cfg)
    truth = _truth_pricer(cfg)
    sigma_mm = cfg.effective_pricing_sigma
    sigma_truth = cfg.sigma

    res = SimResult()
    realized = edge_model = edge_truth = 0.0
    cum_buy = cum_sell = 0.0
    out_of_range = 0

    n = cfg.n_steps
    tau = cfg.T  # CONSTANT: the contract rolls, it does not age

    # Two-sided fill probabilities, skewed by client flow imbalance.
    #
    # This asymmetry is what makes model risk BITE. A pure level mispricing
    # D = v_truth - v_model contributes +D to the model-vs-truth gap on every
    # sale and -D on every purchase, so with balanced flow
    #     gap = D * (n_sell - n_buy)
    # which is mean-zero: the desk loses on the contracts it sells too cheap and
    # gains exactly as much on the ones it buys too cheap. Measured with D = 4.53
    # (30x the half-spread), the mean gap over 60 seeds was -4.3 +/- 2.4 -- i.e.
    # indistinguishable from zero -- and correlated +0.84 with (n_sell - n_buy).
    #
    # Real options flow is not balanced: customers are structurally net buyers of
    # optionality and dealers structurally short it. Set flow_skew > 0 to make
    # the desk take the side that a mispricing actually punishes.
    base = cfg.fill_intensity * cfg.quote_size
    p_lift = float(np.clip(base * (1.0 + cfg.flow_skew), 0.0, 0.98))  # we SELL
    p_hit = float(np.clip(base * (1.0 - cfg.flow_skew), 0.0, 0.98))  # we BUY

    for i in range(n + 1):
        St = float(plan.spine[i])

        v_model = mm.price(St, cfg.K, sigma_mm, tau, cfg.option_type)
        if truth is not None:
            v_truth = truth.price(St, cfg.K, sigma_truth, tau, cfg.option_type)
            v_se = 0.0
        else:
            grid = plan.truth_grid
            if not grid.in_range(St, cfg.K):
                out_of_range += 1
            v_truth = grid.value(St, cfg.K)
            v_se = grid.stderr(St, cfg.K)

        bid = v_model - cfg.half_spread
        ask = v_model + cfg.half_spread

        # Record at the TOP of the tick: result[i] reflects trades through i-1.
        total = cum_buy + cum_sell
        res.t.append(i * plan.dt)
        res.S.append(St)
        res.bid.append(bid)
        res.ask.append(ask)
        res.model_price.append(v_model)
        res.truth_price.append(v_truth)
        res.truth_stderr.append(v_se)
        res.contracts.append(total)
        res.avg_edge.append(realized / total if total else 0.0)
        res.realized_pnl.append(realized)
        res.edge_model.append(edge_model)
        res.edge_truth.append(edge_truth)
        res.fills_buy.append(cum_buy)
        res.fills_sell.append(cum_sell)

        if i == n:
            break  # the last point is a pure mark; no trading after the horizon

        plan.state["tick"] = i

        # Two independent Bernoulli draws, BOTH taken unconditionally before any
        # branching, so the RNG stream does not depend on fill outcomes (§7).
        lifted = rng.random() < p_lift
        hit = rng.random() < p_hit

        if lifted:  # client buys from us at the ask -> we SELL
            cum_sell += cfg.quote_size
            edge_model += (ask - v_model) * cfg.quote_size  # == +half_spread
            edge_truth += (ask - v_truth) * cfg.quote_size
            pnl = realize_trade_pnl(
                plan.draw_life(St, rng), mm, sigma_mm, cfg.K, tau, cfg.r,
                cfg.option_type, ask, "sell", cfg.quote_size,
            )
            realized += pnl
            res.fills.append({"i": i, "side": "SELL", "px": ask, "pnl": pnl})
        if hit:  # client sells to us at the bid -> we BUY
            cum_buy += cfg.quote_size
            edge_model += (v_model - bid) * cfg.quote_size  # == +half_spread
            edge_truth += (v_truth - bid) * cfg.quote_size
            pnl = realize_trade_pnl(
                plan.draw_life(St, rng), mm, sigma_mm, cfg.K, tau, cfg.r,
                cfg.option_type, bid, "buy", cfg.quote_size,
            )
            realized += pnl
            res.fills.append({"i": i, "side": "BUY", "px": bid, "pnl": pnl})

    fallbacks = plan.state["fallbacks"]
    _finalize(cfg, res, plan, fallbacks, out_of_range)

    meta = {
        "engine": "python",
        "truth_source": "grid_mc" if truth is None else "closed_form",
        "hedge_rebalances": plan.life_steps,
        "fallback_hedged_lives": fallbacks,
        "truth_out_of_range_ticks": out_of_range,
    }
    return res.to_dict(), meta


def _finalize(cfg, res: SimResult, plan: _PathPlan, fallbacks: int, out_of_range: int) -> None:
    realized = np.asarray(res.realized_pnl)
    total = res.fills_buy[-1] + res.fills_sell[-1]
    dpnl = np.diff(realized)

    # Mean per-contract mispricing, V_model - V_truth. This is the LEVEL error,
    # and it is the honest way to read model risk: the cumulative
    # `model_vs_truth_gap` below is flow-dependent and cancels to zero under
    # balanced flow (§6.2), whereas this does not.
    mispricing = float(np.mean(np.asarray(res.model_price) - np.asarray(res.truth_price)))

    res.summary = {
        "avg_mispricing": mispricing,
        "final_realized_pnl": float(realized[-1]),
        "final_edge_model": float(res.edge_model[-1]),
        "final_edge_truth": float(res.edge_truth[-1]),
        "model_vs_truth_gap": float(res.edge_model[-1] - res.edge_truth[-1]),
        "realized_vs_truth_gap": float(realized[-1] - res.edge_truth[-1]),
        "total_contracts_traded": float(total),
        "contracts_bought": float(res.fills_buy[-1]),
        "contracts_sold": float(res.fills_sell[-1]),
        "avg_realized_edge": float(realized[-1] / total) if total else 0.0,
        "half_spread": float(cfg.half_spread),
        "pnl_step_vol": float(np.std(dpnl)) if dpnl.size else 0.0,
        "max_drawdown": _max_drawdown(realized),
        "truth_grid_stderr": (
            float(plan.truth_grid.mean_stderr) if plan.truth_grid is not None else 0.0
        ),
        "fallback_hedged_lives": int(fallbacks),
        "truth_out_of_range_ticks": int(out_of_range),
        "models_match": _models_match(cfg),
        "pricing_model": cfg.pricing_model,
        "path_model": cfg.path_model,
        "security": cfg.security,
    }


def _models_match(cfg) -> bool:
    """True only when the MM's model form matches the true process.

    Empirical dynamics are never "matched" -- no closed-form pricer reproduces a
    real security's return process, which is precisely the point.
    """
    if cfg.path_model == "gbm":
        return cfg.pricing_model == "black_scholes"
    if cfg.path_model == "merton":
        return cfg.pricing_model == "merton"
    return False


def _max_drawdown(series: np.ndarray) -> float:
    """Largest peak-to-trough drop, in DOLLARS. Do not divide by anything."""
    if series.size == 0:
        return 0.0
    return float(np.max(np.maximum.accumulate(series) - series))


# ---------------------------------------------------------------------------
# Return distributions (the second tab)
# ---------------------------------------------------------------------------


def simulate_return_distributions(
    cfg, fixture: Fixture | None = None, n_paths: int = 15_000, n_bins: int = 70
) -> dict:
    """Terminal-return distributions for GBM, Merton and (if chosen) the security.

    Histogramming happens HERE, not in the browser: shipping raw samples would be
    megabytes of JSON to render 70 bars (§10.3).
    """
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_steps
    dt = cfg.T / n

    samples: dict[str, np.ndarray] = {}
    paths_out: dict[str, list] = {}
    n_sample_paths = 8

    for model in ("gbm", "merton"):
        dyn = Dynamics(
            model=model, mu=cfg.mu, sigma=cfg.sigma,
            lam=cfg.lam, jump_mean=cfg.jump_mean, jump_std=cfg.jump_std,
        )
        paths = path_from_increments(cfg.S0, log_increments(dyn, (n_paths, n), dt, rng))
        samples[model] = paths[:, -1] / cfg.S0 - 1.0
        paths_out[model] = paths[:n_sample_paths].tolist()

    if cfg.security and fixture is not None:
        source = fixture.returns(cfg.security)
        if cfg.vol_mode == "rescale":
            source = scale_to_vol(source, cfg.sigma)
        n_days = max(1, round(cfg.T * TRADING_DAYS))
        draws = bootstrap_returns(source, (n_paths, n_days), cfg.block_len, rng)
        emp = path_from_increments(cfg.S0, draws)
        samples["empirical"] = emp[:, -1] / cfg.S0 - 1.0
        paths_out["empirical"] = emp[:n_sample_paths].tolist()

    # Shared bins from robust percentiles of the POOLED sample, padded. Raw
    # min/max would let one outlier squash every distribution into a single bar.
    pooled = np.concatenate(list(samples.values()))
    lo = float(np.percentile(pooled, 0.3))
    hi = float(np.percentile(pooled, 99.7))
    pad = 0.05 * (hi - lo) if hi > lo else 0.01
    edges = np.linspace(lo - pad, hi + pad, n_bins + 1)

    models = {
        name: {
            "counts": np.histogram(x, bins=edges)[0].tolist(),
            "stats": _moments(x),
        }
        for name, x in samples.items()
    }

    return {
        "t": [i * dt for i in range(n + 1)],
        "edges": edges.tolist(),
        "models": models,
        "sample_paths": paths_out,
        "n_paths": n_paths,
        "security": cfg.security,
    }


def _moments(x: np.ndarray) -> dict[str, float]:
    mean, std = float(np.mean(x)), float(np.std(x))
    if std > 1e-12:
        z = (x - mean) / std
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4) - 3.0)
    else:
        skew = kurt = 0.0
    return {
        "mean": mean,
        "std": std,
        "skew": skew,
        "excess_kurtosis": kurt,
        "worst": float(np.min(x)),
        "best": float(np.max(x)),
        "var_1pct": float(np.percentile(x, 1.0)),
    }
