# Market Making Simulator — Architecture & Build Specification

A complete engineering specification for an options market-making simulator that makes **model
risk** visible in dollars — and a designed Phase 2 extension to **convertible bonds**.

**Lineage.** The core experiment and its mathematics derive from the Quant Guild Library
*Quantitative Trader* project
(`romanmichaelpaolucci/Quant-Guild-Library` → `2026 Video Lectures/132. …/01 - Quantitative Trader`,
companion video <https://youtu.be/swPOLhSIBHo>). This document specifies a substantially
different system built on that foundation: FastAPI instead of Flask, a dependency-free
front end instead of Jinja + Plotly, a third **empirical** dynamics mode driven by real
historical securities, a performance path through C++, and converts.

This document is written so a quantitative engineer can build the system from this page alone.

---

## Table of contents

1. [Purpose & thesis](#1-purpose--thesis)
2. [What this specifies, and what it deliberately does not](#2-what-this-specifies-and-what-it-deliberately-does-not)
3. [System architecture](#3-system-architecture)
4. [Mathematical core](#4-mathematical-core)
5. [Empirical path dynamics](#5-empirical-path-dynamics)
6. [The market-making engine](#6-the-market-making-engine)
7. [Reproducibility & RNG discipline](#7-reproducibility--rng-discipline)
8. [Data contracts](#8-data-contracts)
9. [The FastAPI layer](#9-the-fastapi-layer)
10. [Return-distribution engine](#10-return-distribution-engine)
11. [Front-end architecture](#11-front-end-architecture)
12. [Performance, and the C++ question](#12-performance-and-the-c-question)
13. [Convertible bonds (Phase 2)](#13-convertible-bonds-phase-2)
14. [Known quirks & design traps](#14-known-quirks--design-traps)
15. [Build guide](#15-build-guide)
16. [Validation suite](#16-validation-suite)
17. [Repo layout & running it](#17-repo-layout--running-it)
18. [Suggested experiments](#18-suggested-experiments)

---

## 1. Purpose & thesis

### 1.1 What the application is

An interactive web app that simulates an options market maker (MM) quoting a two-sided market
**without knowing the true dynamics of the underlying**. The user picks two things
independently:

- the model the MM **prices and hedges with** — its belief;
- the process that **actually drives** the underlying — the truth.

When those disagree, the app makes the resulting **model risk** visible in dollars.

### 1.2 The thesis in one sentence

> When your pricing model matches reality, you collect the bid/ask spread with controlled
> variance. When it is wrong — you price Black–Scholes but the world has jumps — you can lose
> money even though every quote looked positive-expected-value.

This is "picking up pennies in front of a steamroller," made quantitative.

### 1.3 The mechanism

Every tick, the MM:

1. Observes the current underlying price `S_t`, driven by the *true* process.
2. Computes its own model fair value `V_model = pricer.price(S_t, K, σ_mm, T, type)`.
3. Posts a symmetric quote: `bid = V_model − half_spread`, `ask = V_model + half_spread`.
4. Receives random client flow — clients lift the ask (MM **sells**) or hit the bid
   (MM **buys**), each an independent Bernoulli event.
5. For every contract that trades, **immediately realizes its P/L**: simulate that option's
   entire delta-hedged life to expiry under the *true* process — with the MM hedging using
   *its own* model delta — discount back to trade time, and bank it.

### 1.4 Two design decisions that define the project

Both are non-obvious and both are load-bearing.

**Decision 1 — the contract rolls; it does not age.**

The MM quotes a *fresh* option with constant time-to-maturity `T` every tick: today's 3-month
option, then tomorrow's brand-new 3-month option. It is **not** one contract decaying to 0DTE.

*Why:* the desk's risk profile stays stationary. Theta and vega exposure do not drift over the
run, so the P/L story is about **pricing edge and model risk**, not theta decay. Run length
(`horizon`) is therefore decoupled from contract maturity (`T`).

**Decision 2 — every trade is realized at the moment it fills.**

Rather than warehousing inventory and marking it to market, each contract is resolved on the
spot: simulate its hedged life, bank the discounted result, move on.

*Why:* warehoused inventory turns the equity curve into a story about one big directional bet,
burying spread capture underneath it. Realizing at the trade isolates the per-contract edge and
lets the law of large numbers work over hundreds of independent fills.

A consequence: **the desk never carries a position**, so there is no inventory to skew quotes
against. Any Avellaneda–Stoikov-style reservation-price machinery is out of scope by
construction.

### 1.5 The three P/L curves

The entire pedagogy lives in the gap between three cumulative series.

| Curve | Field | Definition | What it isolates |
|---|---|---|---|
| **Realized (equity)** | `realized_pnl` | Actual stochastic cash from each trade's hedged life under the *true* process | The truth, including hedging error and jump losses |
| **Expected (model)** | `edge_model` | `Σ sign × (premium − V_model)` ≡ `half_spread` per contract | What the MM *believes* it is banking |
| **Expected (truth)** | `edge_truth` | `Σ sign × (premium − V_truth)` | The genuine expected edge |

Read them as differences:

- `edge_model − edge_truth` = **systematic mispricing.** Non-zero only when the models disagree.
- `realized_pnl − edge_truth` = **hedging and jump noise.** Mean ≈ 0 under matched models;
  fat-tailed and adverse when hedging a jumpy world with a diffusion delta.

When models match, `edge_model ≈ edge_truth` and `realized_pnl` wobbles upward around them.
When they do not, `edge_model` keeps climbing at the full half-spread — the MM still *thinks*
every fill is profitable — while `edge_truth` sags and `realized_pnl` gets gapped.

---

## 2. What this specifies, and what it deliberately does not

### 2.1 In scope

| Area | Decision |
|---|---|
| **Backend** | FastAPI + Pydantic v2, served by uvicorn |
| **True dynamics** | GBM · Merton jump-diffusion · **historical replay** · **historical bootstrap** |
| **Pricing models** | Black–Scholes · Merton — each with a continuous dividend yield `q` |
| **Front end** | Plain HTML/CSS/JS. No framework, no build step, no npm, no charting library — SVG paths |
| **Performance** | Operation budget, the optimization ladder, and a worked C++/nanobind path |
| **Converts** | Designed Phase 2 — instrument model, Tsiveriotis–Fernandes, staged build |

### 2.2 Explicitly out of scope

**There is no market-data integration and no backtesting engine.** No option-chain fetching, no
vendor APIs, no runtime network dependency, no live quotes. This is a *simulator*.

The one concession to reality is the **empirical dynamics mode** (§5), where the true path is
driven by real historical returns of a bundled security. That data ships as a **static fixture
committed to the repo**, generated once offline by a developer script. At runtime the app reads
a file. It is a fixture, not an integration.

Also out of scope, as in any teaching simulator: an order book and queue position, adverse
selection on arrival, inventory management and quote skewing, transaction and borrow costs, a
full volatility surface (one strike, one maturity), stochastic volatility, multi-asset
structure, discrete dividends and early exercise (for the vanilla tab — converts necessarily
handle American features).

### 2.3 Migration from the Flask/Jinja original

| Original | This spec | Why |
|---|---|---|
| Flask | FastAPI + uvicorn | Typed validation, async-capable, free OpenAPI |
| Manual payload coercion + clamps (~50 lines) | Pydantic v2 `Field(ge=, le=)` | Deleted entirely; better errors |
| Jinja `render_template` + `SIM_DEFAULTS` injection | `StaticFiles` + `GET /api/defaults` | No template engine |
| Plotly 2.35 from CDN (3.5 MB) | Hand-drawn SVG paths (0 KB) | Exact design fidelity, no dependency |
| `path_model ∈ {gbm, merton}` | `+ {historical_replay, historical_bootstrap}` | Real dynamics as truth |
| No dividend yield | Cost-of-carry `b` throughout | Correctness for real securities |
| Raw returns array in JSON (multi-MB) | Server-side histogram counts | Payload size |
| Option life = independent MC draw | Same, but empirical modes can use real windows | Path consistency |

---

## 3. System architecture

### 3.1 The governing principle: compute once, replay client-side

All numerical work happens **once, server-side**, in a single request. The browser receives the
complete time series and replays it tick-by-tick on a timer so it *looks* like a live feed.

This buys determinism (given a seed the run is fixed; animation is presentation only and cannot
perturb the numbers) and a smooth UI (no per-tick round trips). §9.5 covers the streaming
alternative and why it is offered as an option rather than the default.

### 3.2 Module dependency graph

```mermaid
graph TD
    FE["static/<br/>index.html · app.js · style.css · fonts/"]
    API["api/app.py<br/>FastAPI routes, StaticFiles"]
    SCH["api/schemas.py<br/>Pydantic v2 models + validation"]
    ENG["engine/simulator.py<br/>tick loop · trade realization · summary"]
    PATH["engine/paths.py<br/>GBM · Merton · empirical generators"]
    EMP["engine/empirical.py<br/>fixture loader · bootstrap · RN truth grid"]
    PR["engine/pricing.py<br/>GBS · Merton series · PricingModel"]
    KER["engine/_kernels<br/>optional Numba / C++ hot paths"]
    FIX[("data/returns.parquet<br/>static fixture")]

    FE -->|"JSON over HTTP"| API
    API --> SCH
    API --> ENG
    ENG --> PATH
    ENG --> PR
    PATH --> EMP
    EMP --> FIX
    ENG -.->|"if built"| KER
    PR -.->|"if built"| KER
```

Arrows point one way only. `pricing.py` knows nothing about simulation; `simulator.py` knows
nothing about HTTP; `app.py` contains no mathematics; `empirical.py` is the only module that
touches the filesystem. Preserve that layering — it is what makes the model-mismatch experiment
expressible at all (§4.6) and what lets §12's kernels drop in without touching anything else.

### 3.3 Request lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant JS as static/app.js
    participant API as FastAPI
    participant ENG as simulator.py
    participant PATH as paths.py
    participant PR as pricing.py

    U->>JS: click "Run"
    JS->>JS: readConfig() over FIELDS[]
    JS->>API: POST /api/simulate {SimConfig}
    API->>API: Pydantic validates + coerces + clamps
    API->>ENG: run_simulation(cfg)  [sync def -> threadpool]
    ENG->>PATH: build quoting spine
    alt empirical mode
        PATH->>PATH: load fixture, replay or block-bootstrap
        ENG->>ENG: build risk-neutral truth grid (cached)
    end
    loop each tick i = 0..n
        ENG->>PR: mm.price(S_i, K, sigma_mm, T)
        ENG->>PR: truth value (closed form, or grid interp)
        ENG->>ENG: quote, draw 2 Bernoulli fills
        opt on each fill
            ENG->>PATH: option-life sub-path
            loop hedge_steps rebalances
                ENG->>PR: mm.delta(path_j, K, sigma_mm, tau_rem)
            end
            ENG->>ENG: bank discounted hedged P/L
        end
    end
    ENG-->>API: SimResult
    API-->>JS: {config, result}
    JS->>JS: setAttribute('d', ...) on a timer
    JS-->>U: ticking charts + stat strip + verdict
```

### 3.4 The tick loop

```mermaid
flowchart TD
    A["Build full true path S_0..S_n"] --> B["i = 0"]
    B --> C["tau = T (constant — rolling contract)"]
    C --> D["V_model = mm.price(S_i, K, sigma_mm, tau)<br/>V_truth = closed form OR empirical grid"]
    D --> E["bid = V_model - half_spread<br/>ask = V_model + half_spread"]
    E --> F["Append tick state to all series<br/>(reflects trades so far)"]
    F --> G{"i == n ?"}
    G -->|yes| Z["finalize_summary()"]
    G -->|no| H["base = fill_intensity * quote_size<br/>p_lift = base*(1+flow_skew)<br/>p_hit = base*(1-flow_skew)"]
    H --> I{"rng.random() &lt; p_lift<br/>ask lifted"}
    I -->|yes| J["MM SELLS at ask<br/>edge_model += half_spread<br/>edge_truth += ask - V_truth<br/>realized += hedged life P/L"]
    I -->|no| K
    J --> K{"rng.random() &lt; p_hit<br/>bid hit"}
    K -->|yes| L["MM BUYS at bid<br/>edge_model += half_spread<br/>edge_truth += V_truth - bid<br/>realized += hedged life P/L"]
    K -->|no| M["i = i + 1"]
    L --> M
    M --> C
```

**State is recorded at the top of the tick**, before that tick's fills — so `result[i]` reflects
all trades through tick `i−1`. Index `n` is a pure mark; no trading after the horizon.

---

## 4. Mathematical core

Conventions: time in **years**; rates, yields and volatilities **annualized**; options
**European**; `S` spot, `K` strike, `T` time to maturity, `q` continuous dividend yield.

### 4.1 The cost-of-carry primitive

Every closed-form pricer in this system is a thin wrapper over one **generalized
Black–Scholes–Merton** function parameterized by a cost of carry `b`. This is a deliberate
change from the original, which hard-coded `b = r` and could not price a dividend-paying stock.

```
d₁ = [ ln(S/K) + (b + σ²/2)·T ] / (σ·√T)
d₂ = d₁ − σ·√T

Call = S·e^{(b−r)T}·N(d₁) − K·e^{−rT}·N(d₂)
Put  = K·e^{−rT}·N(−d₂) − S·e^{(b−r)T}·N(−d₁)
```

`b` selects the instrument:

| `b` | Instrument |
|---|---|
| `r` | Non-dividend-paying stock (the original's only case) |
| `r − q` | Stock or index with continuous dividend yield `q` |
| `0` | Futures (Black-76) |
| `r − r_f` | FX, `r_f` the foreign rate |

Greeks follow directly (`n(·)` is the standard normal PDF):

```
Δ_call = e^{(b−r)T}·N(d₁)                Δ_put = e^{(b−r)T}·(N(d₁) − 1)
Γ      = e^{(b−r)T}·n(d₁) / (S·σ·√T)     (identical for calls and puts)
ν      = S·e^{(b−r)T}·n(d₁)·√T           (per 1.0 of vol)
Θ_call = −S·e^{(b−r)T}·n(d₁)·σ/(2√T) − (b−r)·S·e^{(b−r)T}·N(d₁) − r·K·e^{−rT}·N(d₂)
Θ_put  = −S·e^{(b−r)T}·n(d₁)·σ/(2√T) + (b−r)·S·e^{(b−r)T}·N(−d₁) + r·K·e^{−rT}·N(−d₂)
```

**Degenerate limits matter.** `T → 0` and `σ → 0` both divide by zero in `d₁`. Floor both at
`1e-12`, which reproduces the correct `±∞` limits by moneyness, and short-circuit `T ≤ 0` to
intrinsic value / the expiry step function. These guards are not optional: the hedge loop
evaluates delta at every rebalance point and the last one sits at a very small remaining
maturity.

```python
"""engine/pricing.py — the closed-form core."""

from __future__ import annotations

import math
from dataclasses import dataclass

# Scalar normal CDF/PDF. Deliberately NOT scipy.stats.norm: scipy's scalar path
# costs tens of microseconds of dispatch overhead per call, and this function
# sits in the innermost hedge loop. See §12.
#
# Use erfc, NOT 0.5*(1 + erf(x/sqrt(2))). The two are algebraically identical but
# the erf form catastrophically cancels in the far-left tail, where 1 + erf(x)
# rounds to exactly 1.0. Measured:
#
#     x        0.5*erfc(-x/sqrt2)        0.5*(1 + erf(x/sqrt2))
#    -6        9.865876450377e-10        9.865876449133e-10     (4 digits lost)
#   -10        7.619853024161e-24        0.0                    (total loss)
#   -20        2.753624118606e-89        0.0                    (total loss)
#
# Deep-OTM strikes and the last rebalance points of a hedge live out there.
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _ncdf(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def _npdf(x: float) -> float:
    return _INV_SQRT2PI * math.exp(-0.5 * x * x)


def _d1_d2(S: float, K: float, b: float, sigma: float, T: float):
    """Generalized d1, d2 with cost of carry b."""
    if T <= 0 or sigma <= 0:
        # At/after expiry (or with no vol) the payoff is deterministic; d1/d2
        # collapse to +/- infinity by moneyness. Flooring reproduces that limit.
        eps = 1e-12
        T = max(T, eps)
        sigma = max(sigma, eps)
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (b + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    return d1, d1 - sigma * sqrtT


def gbs_price(S: float, K: float, T: float, r: float, b: float, sigma: float,
              option_type: str = "call") -> float:
    """Generalized Black-Scholes-Merton price.

    r = discount rate, b = cost of carry. b = r - q for a continuous dividend
    yield q; b = r recovers textbook Black-Scholes.
    """
    if T <= 0:
        intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        return float(intrinsic)

    d1, d2 = _d1_d2(S, K, b, sigma, T)
    carry = math.exp((b - r) * T)
    disc = math.exp(-r * T)
    if option_type == "call":
        return float(S * carry * _ncdf(d1) - K * disc * _ncdf(d2))
    return float(K * disc * _ncdf(-d2) - S * carry * _ncdf(-d1))


def gbs_delta(S: float, K: float, T: float, r: float, b: float, sigma: float,
              option_type: str = "call") -> float:
    """dPrice/dS. This is what the market maker hedges with."""
    if T <= 0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    d1, _ = _d1_d2(S, K, b, sigma, T)
    carry = math.exp((b - r) * T)
    if option_type == "call":
        return float(carry * _ncdf(d1))
    return float(carry * (_ncdf(d1) - 1.0))


def gbs_greeks(S: float, K: float, T: float, r: float, b: float, sigma: float,
               option_type: str = "call") -> dict:
    """Full greek set for a risk display. Not on the hot path."""
    if T <= 0 or sigma <= 0:
        return {"delta": gbs_delta(S, K, T, r, b, sigma, option_type),
                "gamma": 0.0, "vega": 0.0, "theta": 0.0}

    d1, d2 = _d1_d2(S, K, b, sigma, T)
    sqrtT = math.sqrt(T)
    pdf = _npdf(d1)
    carry = math.exp((b - r) * T)
    disc = math.exp(-r * T)

    gamma = carry * pdf / (S * sigma * sqrtT)
    vega = S * carry * pdf * sqrtT
    common = -S * carry * pdf * sigma / (2.0 * sqrtT)
    if option_type == "call":
        theta = common - (b - r) * S * carry * _ncdf(d1) - r * K * disc * _ncdf(d2)
    else:
        theta = common + (b - r) * S * carry * _ncdf(-d1) + r * K * disc * _ncdf(-d2)

    return {"delta": gbs_delta(S, K, T, r, b, sigma, option_type),
            "gamma": float(gamma), "vega": float(vega), "theta": float(theta)}
```

### 4.2 Geometric Brownian Motion

```
dS_t = (μ)·S_t·dt + σ·S_t·dW_t
```

Log-returns are normal, the path is continuous, and a continuously rebalanced delta hedge is
in theory perfect. Applying Itô to `ln S` gives an **exact** discretization — no Euler bias,
which matters because the simulator uses coarse grids:

```
S_{t+Δt} = S_t · exp[ (μ − σ²/2)·Δt + σ·√Δt · Z ],     Z ~ N(0, 1)
```

### 4.3 Merton jump-diffusion

GBM plus a compound-Poisson jump component: between jumps the log-price diffuses; jumps arrive
at rate `λ` per year and multiply the price by `e^Y` with `Y ~ N(μ_j, σ_j²)`.

```
dS_t / S_{t⁻} = μ dt + σ dW_t + (e^Y − 1) dN_t,     N_t ~ Poisson(λt)
```

Returns acquire **fat tails and skew** — negative `μ_j` gives the left-skewed, crash-prone
distribution that breaks a Black–Scholes delta hedge.

**Discretization.** Over a step `Δt`, draw `N ~ Poisson(λΔt)`. The sum of `N` i.i.d.
`N(μ_j, σ_j²)` draws is itself normal, so sample it in one shot:

```
J = 0                        if N = 0
J ~ N(N·μ_j, N·σ_j²)         if N > 0

S_{t+Δt} = S_t · exp[ (μ − σ²/2)·Δt + σ·√Δt·Z + J − λ·k·Δt ]
```

with `k = E[e^Y] − 1 = exp(μ_j + σ_j²/2) − 1`, the **mean proportional jump size**.

### 4.4 The compensator, and the identity it buys

The `−λ·k·Δt` term is not cosmetic. Without it, adding jumps silently changes the drift and `μ`
stops meaning what the control panel says. With it, `μ` stays the exact total expected growth
rate:

```
E[ exp(log-move) ]
  = exp((μ − σ²/2)Δt) · E[exp(σ√Δt·Z)] · E[e^J] · exp(−λkΔt)
```

The Gaussian MGF gives `E[exp(σ√Δt·Z)] = exp(σ²Δt/2)`. The compound-Poisson MGF gives

```
E[e^J] = exp( λΔt·(E[e^Y] − 1) ) = exp(λ·k·Δt)
```

so

```
E[ exp(log-move) ] = exp(μΔt − σ²Δt/2)·exp(σ²Δt/2)·exp(λkΔt)·exp(−λkΔt) = exp(μ·Δt)
```

Therefore `E[S_{t+Δt} | S_t] = S_t·e^{μΔt}`, and

```
E[S_T] = S_0 · e^{μT}
```

**This identity is the test for the path generator** (§15, Stage 2). If the Monte Carlo mean of
`S_T` does not converge to `S_0·e^{μT}`, the compensator is wrong. It catches a missing
compensator, a wrong `k`, a variance-vs-standard-deviation mix-up in the jump draw, and a sign
error, all at once.

The compensator applies to the *real-world path* only. Pricers use their own risk-neutral
adjustment — see below.

### 4.5 Merton (1976): a Poisson-weighted sum, with dividends

Merton's insight: **conditional on exactly `n` jumps before maturity, the terminal price is
again log-normal** — the variance absorbs `n·σ_j²` and the drift absorbs `n·(μ_j + σ_j²/2)`. So
conditionally the option is a Black–Scholes price with shifted volatility and drift. Averaging
over the Poisson law of `n`:

```
Price = Σ_{n=0}^{∞}  w_n · GBS(S, K, T, r_n, b_n, σ_n)
```

with

```
k    = exp(μ_j + σ_j²/2) − 1              mean proportional jump size
λ′   = λ·(1 + k)                          risk-neutral jump intensity
w_n  = e^{−λ′T}·(λ′T)ⁿ / n!               Poisson weights at intensity λ′
σ_n² = σ² + n·σ_j² / T                    conditional variance given n jumps
r_n  = r − λ·k + n·(μ_j + σ_j²/2) / T     conditional DISCOUNT rate
b_n  = r_n − q                            conditional COST OF CARRY
```

Note `μ_j + σ_j²/2 = ln(1 + k)`, so `r_n = r − λk + n·ln(1+k)/T` — the textbook form. The `−λk`
term is the risk-neutral drift compensation, the pricing-side analogue of §4.4.

**The dividend generalization is the only new mathematics here**, and it is subtle enough to
state precisely: **keep `r_n` as the discount rate and set the carry to `b_n = r_n − q`.** It is
tempting to instead subtract `q` from `r_n` everywhere; that is wrong, because the conditional
forward and the conditional discount factor need to move differently.

*Verification.* This form was checked three independent ways at `S=K=100, T=0.5, r=0.03,
σ=0.20, λ=1.5, μ_j=−0.08, σ_j=0.15`, for `q ∈ {0, 0.02, 0.05}`, calls and puts:

- Against an algebraically distinct formulation — Poisson weights at intensity `λ` (not `λ′`)
  with a shifted spot `S_n = S·e^{−λkT}·(1+k)ⁿ`, discount `r`, carry `r − q`. Agreement to
  **~1e-14**.
- Against a 1.5M-path Monte Carlo. Agreement within its standard error (**< 0.005** on values
  near 8).
- Generalized put–call parity `C − P = S·e^{−qT} − K·e^{−rT}`: residual at **machine epsilon**.
- `λ = 0` collapses to `gbs_price` **exactly**.

**Delta is the same weighted sum.** Each term is a GBS price in `S`, and neither the weights nor
`σ_n`, `r_n`, `b_n` depend on `S`, so `∂/∂S` passes through the sum. That is why the delta
implementation is the price implementation with one function swapped — worth knowing before
hunting for a separate closed form.

#### Numerical stability: log-space weights

Computing `e^{−λ′T}(λ′T)ⁿ/n!` directly overflows `n!` and underflows the power for modest `n`.
Compute the log weight with `lgamma`:

```
ln w_n = −λ′T + n·ln(λ′T) − lgamma(n+1)
```

#### The truncation rule needs *two* conditions

```python
if weight < 1e-15 and n > lamT + 10:
    break
```

Both are required. Poisson weights are **not monotonically decreasing** in `n`: they rise to a
mode near `n ≈ λ′T` and only then decay. For large `λ′T` the `n = 0` weight is `e^{−λ′T}`, which
can itself be below `1e-15` — breaking on magnitude alone would terminate immediately and return
a wildly wrong price. The `n > λ′T + 10` guard ensures the loop is past the mode before any
early exit. `n_terms = 60` is the backstop.

```python
def merton_price(S: float, K: float, T: float, r: float, q: float, sigma: float,
                 lam: float, mu_j: float, sigma_j: float,
                 option_type: str = "call", n_terms: int = 60) -> float:
    """Merton (1976) jump-diffusion price with continuous dividend yield q."""
    if T <= 0:
        intrinsic = max(S - K, 0.0) if option_type == "call" else max(K - S, 0.0)
        return float(intrinsic)
    if lam <= 0:                      # no jumps -> exactly generalized BS
        return gbs_price(S, K, T, r, r - q, sigma, option_type)

    k = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lamT = lam * (1.0 + k) * T        # risk-neutral Poisson mean
    log_lamT = math.log(lamT) if lamT > 0 else float("-inf")

    price = 0.0
    for n in range(n_terms):
        log_w = -lamT + n * log_lamT - math.lgamma(n + 1)
        weight = math.exp(log_w)
        if weight < 1e-15 and n > lamT + 10:
            break                     # negligible AND past the Poisson mode
        sigma_n = math.sqrt(sigma * sigma + n * sigma_j * sigma_j / T)
        r_n = r - lam * k + n * (mu_j + 0.5 * sigma_j * sigma_j) / T
        price += weight * gbs_price(S, K, T, r_n, r_n - q, sigma_n, option_type)
    return float(price)


def merton_delta(S: float, K: float, T: float, r: float, q: float, sigma: float,
                 lam: float, mu_j: float, sigma_j: float,
                 option_type: str = "call", n_terms: int = 60) -> float:
    """Merton delta — the same Poisson-weighted sum, of GBS deltas.

    Valid because each term is a GBS price in S, and the weights, sigma_n,
    r_n and b_n are all independent of S.
    """
    if T <= 0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0
    if lam <= 0:
        return gbs_delta(S, K, T, r, r - q, sigma, option_type)

    k = math.exp(mu_j + 0.5 * sigma_j * sigma_j) - 1.0
    lamT = lam * (1.0 + k) * T
    log_lamT = math.log(lamT) if lamT > 0 else float("-inf")

    delta = 0.0
    for n in range(n_terms):
        log_w = -lamT + n * log_lamT - math.lgamma(n + 1)
        weight = math.exp(log_w)
        if weight < 1e-15 and n > lamT + 10:
            break
        sigma_n = math.sqrt(sigma * sigma + n * sigma_j * sigma_j / T)
        r_n = r - lam * k + n * (mu_j + 0.5 * sigma_j * sigma_j) / T
        delta += weight * gbs_delta(S, K, T, r_n, r_n - q, sigma_n, option_type)
    return float(delta)
```

### 4.6 `PricingModel` — the seam that makes mismatch expressible

This small adapter is the architectural hinge of the project. The simulator only ever calls
`.price(...)` and `.delta(...)`; it never learns which model produced the numbers. That is
precisely what lets you instantiate *two* pricers from the *same* config — one for the MM's
belief, one for the truth — and let them disagree.

```python
@dataclass(frozen=True)
class PricingModel:
    """Uniform (price, delta) API over Black-Scholes and Merton."""

    name: str            # "black_scholes" | "merton"
    r: float = 0.0
    q: float = 0.0
    lam: float = 0.0
    mu_j: float = 0.0
    sigma_j: float = 0.0

    def price(self, S: float, K: float, sigma: float, T: float,
              option_type: str = "call") -> float:
        if self.name == "merton":
            return merton_price(S, K, T, self.r, self.q, sigma,
                                self.lam, self.mu_j, self.sigma_j, option_type)
        return gbs_price(S, K, T, self.r, self.r - self.q, sigma, option_type)

    def delta(self, S: float, K: float, sigma: float, T: float,
              option_type: str = "call") -> float:
        if self.name == "merton":
            return merton_delta(S, K, T, self.r, self.q, sigma,
                                self.lam, self.mu_j, self.sigma_j, option_type)
        return gbs_delta(S, K, T, self.r, self.r - self.q, sigma, option_type)
```

Note the signature split: `sigma` is a **call argument** while `r`, `q` and the jump parameters
are **instance state**. Deliberate — it lets the MM plug in its own `pricing_sigma` while the
truth pricer uses the real `sigma`, through an identical interface.

---

## 5. Empirical path dynamics

This is the one genuinely new engine feature. Everything else in this document is either
carried over or an analysis section.

### 5.1 The idea

Beyond `gbm` and `merton`, the true dynamics can be the **actual historical behaviour of a real
security**. The MM still prices with Black–Scholes or Merton; the world now moves the way NVDA
or GME actually moved. Model risk stops being model-vs-model and becomes model-vs-reality —
real volatility clustering, real earnings gaps, real crashes, real skew and kurtosis that no
two-parameter jump model reproduces.

### 5.2 Data as a fixture, not an integration

A **dev-only** script generates a committed file. `yfinance` is a dev dependency, never a
runtime one. At runtime the app reads a local file — no network, no key, no vendor.

```
scripts/build_history.py   (dev-only; run once, by hand)
        │
        ▼
data/returns.parquet       (committed; 49,115 rows, 556 KB)
data/securities.json       (committed; per-ticker metadata)
```

**Store split-adjusted but NOT dividend-adjusted log returns**, plus a static per-ticker
trailing dividend yield. This is the theoretically correct split: the simulated path is the
*price* process, and dividends enter through the pricer's `q`.

> ### ⚠ The dividend double-count trap
>
> `yfinance`'s `auto_adjust=True` (the default since 0.2.x) returns **total-return** closes,
> adjusted for both splits and dividends. If you build returns from those *and* set `q > 0`, you
> count the dividend twice — once inside the return series and once in the carry. The path then
> drifts too low relative to the pricer's forward, and every quote is subtly mispriced in a way
> that looks like model risk but is a data bug.
>
> Fetch with `auto_adjust=False` and use the split-adjusted **`Close`**, not `Adj Close`.

Only the return *series* is bundled. The price level comes from the existing `S0` control, so
the fixture stays tiny and the control panel is unchanged.

```python
"""scripts/build_history.py — DEV ONLY. Run once; commit the output."""

import json
import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["SPY", "QQQ", "IWM", "AAPL", "NVDA", "TSLA", "META", "GME", "GLD", "TLT"]
START = "2006-01-01"

frames, meta = [], {}
for t in TICKERS:
    tk = yf.Ticker(t)
    # auto_adjust=False so `Close` is split-adjusted but NOT dividend-adjusted.
    # Using `Adj Close` here would double-count dividends against the pricer's q.
    px = tk.history(start=START, auto_adjust=False)["Close"].dropna()
    logret = np.log(px / px.shift(1)).dropna()

    frames.append(pd.DataFrame({"ticker": t, "date": logret.index.date,
                                "logret": logret.to_numpy()}))

    ann_vol = float(logret.std() * np.sqrt(252))
    # Trailing 12m cash dividends / last price -> a static continuous-yield proxy.
    divs = tk.dividends
    recent = divs[divs.index >= divs.index.max() - pd.Timedelta(days=365)] if len(divs) else []
    div_yield = float(sum(recent) / px.iloc[-1]) if len(recent) else 0.0

    meta[t] = {
        "start": str(logret.index.date.min()),
        "end": str(logret.index.date.max()),
        "n_days": int(len(logret)),
        "ann_vol": round(ann_vol, 4),
        "div_yield": round(div_yield, 4),
        "ann_skew": round(float(logret.skew()), 3),
        "ann_excess_kurtosis": round(float(logret.kurtosis()), 3),
    }

pd.concat(frames, ignore_index=True).to_parquet("data/returns.parquet", index=False)
with open("data/securities.json", "w") as fh:
    json.dump(meta, fh, indent=2)
```

### 5.3 Bundled universe

Chosen for **tail diversity**, not just liquidity — the point is that model risk should vary
sharply across them.

| Ticker | Role in the experiment |
|---|---|
| `SPY` | Index benchmark. Persistent variance risk premium, strong negative skew |
| `QQQ` | Tech beta — higher vol, same structural shape |
| `IWM` | Small caps — different skew profile |
| `AAPL` | Mega-cap single name: earnings jumps plus a real dividend (exercises `q`) |
| `NVDA` | Extreme realized vol and huge earnings gaps — the steamroller, in real data |
| `TSLA` | Fat tails, retail-driven flow |
| `META` | The **−26% single day** (3 Feb 2022) — a textbook real jump |
| `GME` | The **January 2021 squeeze** — the most extreme event in the window |
| `GLD` | Non-equity, calmer tails — the contrast case |
| `TLT` | Rates: negative equity correlation, regime shifts, meaningful `q` |

A ~20-year window from 2006 captures 2008, the 2010 flash crash, 2011, 2015, 2018
"volmageddon", March 2020, and 2022. Inception differs per ticker (TSLA 2010, META 2012, GLD
2004) — `securities.json` records each series' true start and the UI must surface it, because a
user asking for 20 years of TSLA will silently get 15.

### 5.4 Two sub-modes

**`historical_replay`** — walk the actual return sequence from a chosen start date.
Deterministic: one path per (ticker, start). This is the "what actually happened" demo, and it
is the right mode for a specific event (point it at 2020-02-01 and watch COVID).

**`historical_bootstrap`** — resample the empirical returns to generate *new* paths with the
same statistical character. Stochastic, so seeds work and the law of large numbers still
reveals the per-contract edge across many fills.

Use a **stationary (moving-block) bootstrap**, not IID:

- **IID bootstrap** shuffles individual days. It preserves the marginal distribution — fat
  tails, skew, kurtosis — but **destroys volatility clustering** and every autocorrelation.
  Paths become "GBM with a fat-tailed marginal."
- **Block bootstrap** resamples contiguous runs of length `L`, so within-block clustering
  survives. With geometric block lengths (mean `L`) the resampled series is stationary, which
  avoids the edge artifacts of fixed blocks.

The difference is instructive enough to expose as a UI toggle: run the same seed under both and
watch the realized-P/L variance change while the terminal-return histogram barely moves. That
is a clean demonstration that **path dependence, not just tail fatness, is what hurts a hedger**.

```python
def block_bootstrap(returns: np.ndarray, n: int, mean_block: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Stationary bootstrap (Politis-Romano) of `n` log returns.

    Block lengths are Geometric(1/mean_block), giving a stationary resample.
    Start indices are uniform; wrap-around keeps every observation reachable.
    Set mean_block = 1.0 to recover the IID bootstrap.
    """
    m = len(returns)
    out = np.empty(n)
    filled = 0
    p = 1.0 / max(mean_block, 1.0)
    while filled < n:
        start = rng.integers(0, m)
        length = 1 if p >= 1.0 else int(rng.geometric(p))
        length = min(length, n - filled)
        idx = (start + np.arange(length)) % m          # wrap-around
        out[filled:filled + length] = returns[idx]
        filled += length
    return out
```

### 5.5 The time grid is pinned to trading days

The fixture is **daily**. The synthetic modes let `dt = horizon / n_steps` be anything; empirical
mode cannot — you have no 4-hour returns.

**Rule: in empirical mode, `n_steps` counts trading days and `horizon` becomes derived.**

```
dt      = 1 / 252
horizon = n_steps / 252            (read-only in the UI, recomputed live)
```

The same applies to the option's life. A contract with maturity `T` spans
`n_days = round(T · 252)` trading days, and `hedge_steps` selects a **rebalancing stride**
rather than an arbitrary grid:

```
stride = max(1, round(n_days / hedge_steps))
```

So `hedge_steps ≥ n_days` means daily rebalancing — which is what a real desk does anyway, and
a good default in empirical mode. The UI should clamp and explain rather than silently
reinterpret the control.

### 5.6 The hard part: what is "truth" without a closed form?

Under GBM or Merton there is a closed-form `V_truth`. Under an empirical process there is not —
and the entire pedagogy rests on the `edge_model` vs `edge_truth` gap. This needs a real answer.

**Step 1 — risk-neutralize the empirical measure.** The historical returns carry a *real-world*
drift. Pricing requires a measure under which the discounted price is a martingale. Use the
**mean-correcting transform**: shift the log returns so the empirical measure satisfies the
martingale condition exactly.

Given empirical log returns `{x_i}` with sample mean `x̄`, let

```
c  = (1/M)·Σ exp(x_i − x̄)              the centred sample's MGF at 1
a  = (r − q)·dt − ln c
x̂_i = x_i − x̄ + a
```

Then `E[exp(x̂)] = exp((r − q)·dt)` **exactly** — the discounted, dividend-adjusted price is a
martingale under the resampled measure, while every higher moment (skew, kurtosis, and under
block bootstrap the clustering) is preserved. This is the standard construction for empirical /
bootstrap option pricing.

The rigorous alternative is the **Esscher transform**, which tilts the measure exponentially
rather than shifting it and has a cleaner economic justification. It costs a root-solve per
calibration and changes higher moments. Mean-correction is the right default here; note the
alternative and move on.

**Step 2 — Monte Carlo onto a cached grid.** Pricing every tick by Monte Carlo would be
catastrophically slow (§12). Instead, build a grid **once per run**, over log-moneyness, and
interpolate:

```
grid axis:  x = ln(S/K)  ∈  [−0.6, +0.6], ~121 points
fixed:      T (the rolling maturity — constant by Decision 1), r, q, option_type
paths:      ~50k risk-neutralized bootstrap paths of length round(T·252)
value:      V_truth(x) = e^{−rT}·E[ payoff ]
```

Because the contract rolls at **constant** `T`, the grid is one-dimensional — a decisive
simplification that falls straight out of Decision 1. Build it once, spline-interpolate at every
tick, and the per-tick cost drops to a table lookup.

```python
def build_truth_grid(returns: np.ndarray, cfg, rng, n_paths: int = 50_000,
                     n_x: int = 121, x_max: float = 0.6):
    """Risk-neutral MC value of the rolling contract vs log-moneyness."""
    n_days = max(1, round(cfg.T * 252))
    dt = 1.0 / 252.0

    # --- mean-correcting risk-neutral transform (exact martingale) ---
    centred = returns - returns.mean()
    c = float(np.mean(np.exp(centred)))
    shift = (cfg.r - cfg.q) * dt - math.log(c)
    rn_returns = centred + shift

    # --- simulate terminal values from S = 1.0, then scale by moneyness ---
    paths = np.empty(n_paths)
    for i in range(n_paths):
        draw = block_bootstrap(rn_returns, n_days, cfg.block_len, rng)
        paths[i] = math.exp(draw.sum())

    xs = np.linspace(-x_max, x_max, n_x)
    disc = math.exp(-cfg.r * cfg.T)
    vals = np.empty(n_x)
    for j, x in enumerate(xs):
        # S/K = e^x, so payoff per unit strike is (e^x * ST_rel - 1)^+
        ratio = math.exp(x) * paths
        pay = np.maximum(ratio - 1.0, 0.0) if cfg.option_type == "call" \
            else np.maximum(1.0 - ratio, 0.0)
        vals[j] = disc * pay.mean()
    return xs, vals            # V_truth(S, K) = K * interp(ln(S/K))
```

Values are computed **per unit strike** and scaled by `K` at lookup — so the grid is reusable
across strikes and numerically better behaved.

**Step 3 — own the estimation error.** This is a feature, not a wart. With empirical dynamics
the truth must itself be *estimated*, so **estimation error becomes a third visible source of
model risk**, on top of model-form error and hedging error. Report the grid's Monte Carlo
standard error alongside `edge_truth` and draw it as a confidence band. A student who learns
that "the truth line has error bars too" has learned something real about production quant work.

The alternative — omit `edge_truth` in empirical mode and show only realized vs model — is
simpler but throws away the most interesting comparison. Do not take it.

### 5.7 Volatility normalization

If the user sets `σ = 0.20` but NVDA realized 0.55, two defensible behaviours. Expose both:

- **`actual` (default).** Use the security's real volatility. The `σ` control becomes
  display-only on the truth side and the UI must say so. Honest to "the real dynamics of a
  security," and the resulting mismatch (MM pricing 20 vol into a 55 vol world) is itself a
  superb lesson in vol misestimation — distinct from model-form error.
- **`rescale`.** Multiply the empirical returns by `σ_target / σ_empirical`. Isolates *shape*
  (skew, kurtosis, clustering) from *level*, making the matched-vs-mismatched comparison
  apples-to-apples. This is the mode for asking "does GBM fail because the vol is wrong, or
  because the *shape* is wrong?" — and the answer is instructive.

### 5.8 Path generation

```python
def build_spine(cfg, rng, fixture) -> np.ndarray:
    """The quoting spine: the underlying path the MM observes."""
    if cfg.path_model in ("gbm", "merton"):
        return _synthetic_path(cfg, rng)          # §4.2 / §4.3

    rets = fixture.returns(cfg.security)          # 1-D log returns
    if cfg.vol_mode == "rescale":
        rets = rets * (cfg.sigma / fixture.ann_vol(cfg.security))

    if cfg.path_model == "historical_replay":
        start = fixture.index_of(cfg.security, cfg.start_date)
        if start + cfg.n_steps > len(rets):
            raise ValueError(
                f"{cfg.security}: {cfg.n_steps} trading days from "
                f"{cfg.start_date} runs past the end of the series"
            )
        draw = rets[start:start + cfg.n_steps]
    else:
        draw = block_bootstrap(rets, cfg.n_steps, cfg.block_len, rng)

    return cfg.S0 * np.exp(np.concatenate([[0.0], np.cumsum(draw)]))
```

In **replay** mode the option-life sub-path should use the **actual subsequent window** where
one exists, falling back to a bootstrap draw when a contract's life would run past the end of
the data. That fallback must be reported in the summary, not silent — see §14.

---

## 6. The market-making engine

### 6.1 The two pricers

```python
def _mm_pricer(cfg) -> PricingModel:
    """The pricer the MM quotes and hedges with — its belief."""
    if cfg.pricing_model == "merton":
        return PricingModel("merton", r=cfg.r, q=cfg.q, lam=cfg.lam,
                            mu_j=cfg.jump_mean, sigma_j=cfg.jump_std)
    return PricingModel("black_scholes", r=cfg.r, q=cfg.q)


def _truth_pricer(cfg):
    """The truth. Closed form for synthetic modes; a grid for empirical ones."""
    if cfg.path_model == "merton":
        return PricingModel("merton", r=cfg.r, q=cfg.q, lam=cfg.lam,
                            mu_j=cfg.jump_mean, sigma_j=cfg.jump_std)
    if cfg.path_model == "gbm":
        return PricingModel("black_scholes", r=cfg.r, q=cfg.q)
    return None            # empirical: use the §5.6 grid instead
```

In the Merton case both pricers read the **same** `lam`, `jump_mean`, `jump_std` — so "the MM
has the right model" means "right model **and** exactly right parameters." A natural extension
is to add `mm_lam`, `mm_jump_mean`, `mm_jump_std` and let the MM be right about the *form* while
wrong about the *calibration* — arguably the more realistic failure mode. Volatility is already
separable via `pricing_sigma`; follow that template.

### 6.2 Quoting and client flow

```python
tau = cfg.T                               # constant — the contract rolls
v_model = mm.price(St, cfg.K, sig_mm, tau, cfg.option_type)
v_truth = truth_value(St, cfg.K, tau)     # closed form or grid interpolation

bid = v_model - cfg.half_spread
ask = v_model + cfg.half_spread
```

Note the asymmetry: the MM prices with `sig_mm` (its own vol belief), truth with the real
`sigma` or the empirical grid. Both use the same `r`, `q`.

Client flow is two **independent** Bernoulli draws per tick, one per side. Both can fill on the
same tick, or neither:

```python
base   = cfg.fill_intensity * cfg.quote_size
p_lift = float(np.clip(base * (1.0 + cfg.flow_skew), 0.0, 0.98))   # we SELL
p_hit  = float(np.clip(base * (1.0 - cfg.flow_skew), 0.0, 0.98))   # we BUY

lifted = rng.random() < p_lift   # client BUYS from us at the ask
hit    = rng.random() < p_hit    # client SELLS to us at the bid
```

Quotes are always symmetric around `V_model` — there is no inventory to skew against
(Decision 2). Expected fills over a run: `(p_lift + p_hit)·n_steps`. At defaults
(`base = 0.35`, `flow_skew = 0`, `n_steps = 250`) that is **175 contracts**, and expected
spread capture is `175 × 0.15 = $26.25`.

> ### ⚠ `flow_skew` is not a garnish — without it, model risk is invisible
>
> This is the least obvious property of the whole design, and it was found by testing rather
> than by reasoning.
>
> A pure level mispricing `D = V_truth − V_model` contributes **`+D` to the model-vs-truth gap
> on every sale and `−D` on every purchase**. So with balanced flow,
>
> ```
> gap = D · (n_sell − n_buy)
> ```
>
> which is **mean-zero**. The desk loses on the contracts it sold too cheap and gains exactly as
> much on the ones it bought too cheap. Measured over 60 seeds with `λ=4, μ_j=−0.12` — where the
> ATM mispricing is `D = 4.53`, **thirty times the half-spread** — the mean gap was
> `−4.3 ± 2.4` (indistinguishable from zero) and correlated **+0.84** with `n_sell − n_buy`.
> Realized edge came in at `+0.19 ± 0.05`: no systematic loss at all.
>
> A symmetric market maker with symmetric flow is **immune in expectation to a level
> mispricing**. Model risk shows up purely as variance.
>
> That is a real economic result, not a bug — but it means the steamroller has no teeth until
> the flow is one-sided. Which is also the realistic case: customers are structurally net
> buyers of optionality and dealers structurally short it. Measured, `fill_intensity = 0.5`,
> 40 seeds, mean `max_drawdown` across those seeds. Regenerate with
> `uv run python scripts/flow_skew_study.py`:
>
> | Scenario | `flow_skew` | `avg_realized_edge` | `max_drawdown` |
> |---|---:|---:|---:|
> | Matched (BS/GBM) | 0.0 | +0.147 ± 0.004 | 3 |
> | Matched (BS/GBM) | 1.0 | +0.155 ± 0.004 | 4 |
> | **Steamroller (BS/Merton)** | 0.0 | **+0.137 ± 0.073** | 95 |
> | **Steamroller (BS/Merton)** | 0.5 | **−1.291 ± 0.121** | 345 |
> | **Steamroller (BS/Merton)** | 1.0 | **−2.622 ± 0.202** | 649 |
> | Right model (Merton/Merton) | 1.0 | +0.084 ± 0.064 | 92 |
>
> Read the last two rows together: **same jumpy world, same fully one-sided flow.** Wrong model
> loses 17× the half-spread per contract; right model still banks it. That is the cleanest
> statement of the lesson this application exists to teach, and it is unavailable at
> `flow_skew = 0`.
>
> The matched rows also confirm the mechanism: with the right model there is no mispricing to be
> exposed to, so skew changes nothing.

### 6.3 Realizing a trade

```python
def realize_trade_pnl(cfg, mm, sig_mm, S_start, premium, side, qty, rng,
                      path=None) -> float:
    """Full-life, delta-hedged P/L of one option trade, PV'd to trade time."""
    m = max(1, int(cfg.hedge_steps))
    tau, dth, r = cfg.T, cfg.T / m, cfg.r
    growth = math.exp(r * dth)          # one-step financing factor

    if path is None:
        path = simulate_option_life(cfg, S_start, rng)   # length m + 1

    n_opt = qty if side == "buy" else -qty               # signed position
    pnl = (premium * qty) if side == "sell" else (-premium * qty)

    for j in range(m):
        s_rem = tau - j * dth                            # option's own decay
        delta = mm.delta(path[j], cfg.K, sig_mm, s_rem, cfg.option_type)
        h = -n_opt * delta                               # model-delta-neutral
        step = h * (path[j + 1] - path[j] * growth)      # excess over financing
        pnl += math.exp(-r * (j * dth)) * step

    payoff = (max(path[m] - cfg.K, 0.0) if cfg.option_type == "call"
              else max(cfg.K - path[m], 0.0))
    pnl += math.exp(-r * tau) * n_opt * payoff
    return float(pnl)
```

Three details that are easy to get wrong:

- **`h = −n_opt · Δ`.** Short a call (`n_opt = −q`) gives `h = +q·Δ` — long stock. Correct.
- **The financing factor.** The increment is `h·(S_{j+1} − S_j·e^{r·dth})`, *not*
  `h·(S_{j+1} − S_j)`. The hedge is funded by borrowing `h·S_j` at `r`, so the position must
  beat its financing cost. This is what makes the result drift-independent.
- **`s_rem = tau − j·dth`.** Delta is evaluated at the option's *remaining* maturity, which
  decays across the hedge loop. It is the option's own life that ages, not the rolling contract
  the MM quotes.

### 6.4 Why a hedged option banks exactly the half-spread

This is the analytical heart of the simulator. Total discounted P/L of the package:

```
PnL = ± premium·q
    + Σ_j  e^{−r·t_j} · h_j · (S_{j+1} − S_j·e^{r·dth})
    + e^{−rT} · n_opt · payoff
```

In the continuous limit, with `h_t = −n_opt·Δ_t`, the sum becomes

```
−n_opt · ∫₀ᵀ e^{−rt} · Δ_t · (dS_t − r·S_t·dt)
```

Apply Itô to the discounted option value `e^{−rt}·V(t, S_t)` under the model the MM hedges with:

```
d(e^{−rt}V) = e^{−rt}·[ Δ·dS + (V_t + ½σ²S²V_SS − rV)·dt ]
```

The Black–Scholes PDE gives `V_t + ½σ²S²V_SS + rS·V_S − rV = 0`, i.e.
`V_t + ½σ²S²V_SS − rV = −rS·Δ`. Substituting:

```
d(e^{−rt}V) = e^{−rt}·Δ·(dS − rS·dt)
```

Integrate from `0` to `T` with `V_T = payoff`:

```
∫₀ᵀ e^{−rt}·Δ_t·(dS_t − rS_t dt) = e^{−rT}·payoff − V_0
```

Substituting back:

```
PnL = ± premium·q − n_opt·(e^{−rT}·payoff − V_0) + e^{−rT}·n_opt·payoff
    = ± premium·q + n_opt·V_0
```

The payoff terms **cancel exactly**:

| Side | `n_opt` | Premium term | Total P/L |
|---|---|---|---|
| MM **sells** at `ask` | `−q` | `+premium·q` | `q·(ask − V_0)` = `q · half_spread` |
| MM **buys** at `bid` | `+q` | `−premium·q` | `q·(V_0 − bid)` = `q · half_spread` |

**Both sides bank `+half_spread`, and `μ` never appears.** Buying below fair and selling above
fair around a *correct* fair value realizes positive expectancy regardless of which way the
underlying goes. This is the result the whole system exists to demonstrate.

**Where it breaks.** The derivation rests on two assumptions, and both failure modes are
exactly what the app is built to show:

1. **Continuous hedging.** Discrete rebalancing leaves a residual driven by gamma and the
   realized-vs-hedged variance mismatch. Variance falls roughly `∝ 1/hedge_steps` — which is
   why raising **hedge rebalances** visibly tightens the realized curve.

   The residual's *mean* is not exactly zero either, and this surprises people. Measured on
   the reference implementation, the bias is

   ```
   bias ≈ −½ · Γ · S² · μ² · T · Δt
   ```

   — **quadratic in the drift, so negative for both signs of `μ`**, and first-order in `Δt`, so
   it halves every time `hedge_steps` doubles. At `μ = 0.40`, `T = 0.25`, ATM, it costs about
   `−0.028` against a `0.15` half-spread at 50 rebalances, and `−0.007` at 200. The measured
   values track that formula to within ~30%.

   This is a genuine property of discrete hedging, **not a defect**: §6.4 proves
   drift-independence in the *continuous* limit, and nothing stronger. Two practical
   consequences. Do not write a test asserting drift-independence at coarse `hedge_steps` — it
   will fail correctly. And when running large `|μ|`, hedge finely or the "matched" baseline
   will look slightly lossy for reasons that have nothing to do with model risk.
2. **The PDE identity holds under the true dynamics.** With jumps the generator is not the
   Black–Scholes operator: `V(S·e^Y) − V(S) ≠ Δ·S·(e^Y − 1)` for any finite jump. The
   difference is the **unhedged jump loss**, and because the option is convex it is
   systematically adverse to a short position. That inequality *is* the steamroller, in one
   line of algebra. Under empirical dynamics the same inequality applies to every real gap in
   the data — plus the vol-clustering effect, which no closed-form model captures at all.

### 6.5 Summary statistics

| Key | Formula |
|---|---|
| `final_realized_pnl` | `realized_pnl[-1]` |
| `final_edge_model` | `edge_model[-1]` |
| `final_edge_truth` | `edge_truth[-1]` |
| `model_vs_truth_gap` | `edge_model[-1] − edge_truth[-1]` — the mispricing |
| `realized_vs_truth_gap` | `realized_pnl[-1] − edge_truth[-1]` — hedging/jump noise |
| `total_contracts_traded` | `fills_buy[-1] + fills_sell[-1]` |
| `avg_realized_edge` | `realized_pnl[-1] / total_contracts` — **the headline number** |
| `half_spread` | Echo, for direct comparison |
| `pnl_step_vol` | `std(diff(realized_pnl))` |
| `max_drawdown` | Max peak-to-trough of `realized_pnl`, in dollars |
| `truth_grid_stderr` | MC standard error of `V_truth` — empirical modes only |
| `models_match` | `bool` |

The headline comparison is **`avg_realized_edge` vs `half_spread`**. Matched: they agree.
Mismatched: `avg_realized_edge` collapses and can go negative while `half_spread` is unchanged.
`pnl_step_vol` and `max_drawdown` quantify the risk side of the same trade-off.

`max_drawdown` is a peak-to-trough measure on a **dollar P/L series**, so it returns dollars,
not a percentage. Do not divide by anything.

---

## 7. Reproducibility & RNG discipline

**One generator, threaded everywhere.** A single `np.random.default_rng(cfg.seed)` is created in
`run_simulation` and passed by reference into path generation, the truth grid, fill draws, and
every per-trade sub-path. No second RNG, no reseeding.

**Consumption order:**

1. **The spine first** — `n_steps` normals, plus Poisson and jump draws under Merton, or
   block-bootstrap index draws under empirical. (Replay consumes nothing: it reads the actual
   historical window.)
2. **Then the truth grid** (empirical modes only) — ~50k bootstrap draws, sized to the spine.
3. Per tick: exactly two `rng.random()` calls (both drawn **unconditionally**, before branching
   on the outcome), then a variable number of sub-path draws depending on which sides filled.

> **This ordering was corrected during implementation.** An earlier draft said to build the
> grid *first*, reasoning that it would keep the spine stable. That is backwards: drawing the
> spine first is precisely what makes it independent of every grid parameter, and the grid must
> come second anyway because **its bounds are computed from the spine** (§5.6). Building it
> first forced a fixed `±0.6` moneyness window, which on a GME/2020 replay left **209 of 251
> ticks clamped to the grid edge** — reporting a truth value of `86` against a model price of
> `3220`, and a `model_vs_truth_gap` of `−5626`. With the corrected order the same run has zero
> out-of-range ticks.

Two useful consequences:

- **The spine is stable across `hedge_steps`.** Because the whole path is drawn before any
  fills, changing `hedge_steps`, `half_spread`, or the pricing model leaves the plotted
  underlying identical for a fixed seed. Only the P/L changes — which makes A/B comparison
  clean: change one knob and you are looking at the same market.
- **P/L is seed-stable only for a fixed config.** Anything that alters how many draws are
  consumed per trade (`hedge_steps`, `path_model`) or how many trades occur (`fill_intensity`,
  `quote_size`) shifts the whole downstream stream. Do not expect draw-for-draw comparability
  across those; compare distributions over many seeds instead.

**`historical_replay` is doubly deterministic** — given `(security, start_date, n_steps)` the
spine does not depend on the seed at all. The seed still drives fills and any fallback
sub-paths. Surface this in the UI so a user changing the seed and seeing an identical price
chart is not confused.

---

## 8. Data contracts

### 8.1 `SimConfig` — a Pydantic v2 model

Pydantic replaces the original's hand-rolled coercion layer *and* its manual clamps. Constraints
live on the field, are enforced on parse, produce a structured 422 with the offending field
named, and appear automatically in the OpenAPI schema.

```python
"""api/schemas.py"""

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

PathModel = Literal["gbm", "merton", "historical_replay", "historical_bootstrap"]
PricingModelName = Literal["black_scholes", "merton"]


class SimConfig(BaseModel):
    model_config = {"extra": "forbid"}     # typo in a field name -> 422, not silence

    # --- Contract -------------------------------------------------------
    S0: float = Field(100.0, gt=0, description="Initial underlying price")
    K: float = Field(100.0, gt=0, description="Strike, fixed for every rolling contract")
    T: float = Field(0.25, ge=1e-3, le=5.0, description="CONSTANT maturity quoted each tick")
    option_type: Literal["call", "put"] = "call"

    # --- True dynamics --------------------------------------------------
    path_model: PathModel = "gbm"
    mu: float = Field(0.05, ge=-1.0, le=1.0, description="Real-world drift")
    sigma: float = Field(0.20, gt=0, le=3.0, description="True diffusive vol")
    lam: float = Field(1.0, ge=0, le=50.0, description="Merton jump intensity")
    jump_mean: float = Field(-0.05, ge=-1.0, le=1.0)
    jump_std: float = Field(0.10, ge=0, le=1.0)

    # --- Empirical mode -------------------------------------------------
    security: Optional[str] = Field(None, description="Ticker; required in empirical modes")
    start_date: Optional[str] = Field(None, description="ISO date; historical_replay only")
    block_len: float = Field(20.0, ge=1.0, le=250.0,
                             description="Mean bootstrap block, trading days. 1.0 = IID")
    vol_mode: Literal["actual", "rescale"] = "actual"

    # --- Pricing --------------------------------------------------------
    pricing_model: PricingModelName = "black_scholes"
    r: float = Field(0.02, ge=-0.05, le=0.25, description="Risk-free rate")
    q: float = Field(0.0, ge=0.0, le=0.25, description="Continuous dividend yield")
    pricing_sigma: Optional[float] = Field(None, gt=0, le=3.0,
                                           description="MM's vol; None = true sigma")

    # --- Market making --------------------------------------------------
    half_spread: float = Field(0.15, ge=0, le=50.0)
    quote_size: float = Field(1.0, gt=0, le=100.0)
    fill_intensity: float = Field(0.35, ge=0, le=1.0)
    flow_skew: float = Field(0.0, ge=-1.0, le=1.0,
                             description="Client flow imbalance; +1 = clients only lift the ask")

    # --- Simulation -----------------------------------------------------
    hedge_steps: int = Field(30, ge=2, le=200, description="Rebalances per option life")
    n_steps: int = Field(250, ge=10, le=2000, description="Quoting ticks")
    horizon: float = Field(1.0, ge=1e-3, le=50.0,
                           description="Run length, years. DERIVED in empirical modes")
    seed: Optional[int] = Field(42, description="None = nondeterministic")

    @model_validator(mode="after")
    def _check_mode(self):
        if self.path_model.startswith("historical"):
            if not self.security:
                raise ValueError("security is required for historical path models")
            # Empirical data is daily: the grid is pinned to trading days (§5.5).
            object.__setattr__(self, "horizon", self.n_steps / 252.0)
        if self.path_model == "historical_replay" and not self.start_date:
            raise ValueError("start_date is required for historical_replay")
        return self

    @property
    def effective_pricing_sigma(self) -> float:
        return self.sigma if self.pricing_sigma is None else self.pricing_sigma
```

Everything the original did in ~50 lines of `try/except` coercion and post-hoc clamping is now
declarative. Note two deliberate choices: `extra="forbid"` turns a front-end typo into a loud
422 rather than a silently-defaulted field, and `horizon` is **overwritten** in empirical modes
rather than validated against — the UI shows it read-only and recomputes live.

### 8.2 `SimResult`

**Every array has length `n_steps + 1`** and is index-aligned with `t`.

| Field | Meaning | Notes |
|---|---|---|
| `t` | Time, years | `i · horizon/n_steps` |
| `S` | Underlying price | The quoting spine |
| `bid` / `ask` | MM quotes on the option | `model_price ∓ half_spread` |
| `model_price` | MM's model fair value | Uses `effective_pricing_sigma` |
| `truth_price` | True fair value | Closed form, or grid interpolation |
| `truth_stderr` | MC standard error of `truth_price` | Empirical modes only; else zeros |
| `contracts` | Cumulative contracts traded | Gross volume — the desk holds no position |
| `avg_edge` | Running `realized_pnl / contracts` | Should approach `half_spread` |
| `realized_pnl` | Cumulative realized P/L | The equity curve |
| `edge_model` | Cumulative MM-believed edge | A straight line in fill count |
| `edge_truth` | Cumulative true expected edge | The honest benchmark |
| `fills_buy` / `fills_sell` | Cumulative contracts by side | |

Names are chosen to say what the arrays hold. The original called these `inventory`, `hedge`,
`mtm_model`, and `mtm_truth` — none of which described their contents (there is no inventory,
`hedge` was an edge average, and nothing is marked to market). Renaming is worth the churn.

### 8.3 JSON envelope

```json
{
  "config": { "...": "the validated, post-coercion SimConfig" },
  "result": { "...": "SimResult arrays + summary" },
  "meta":   { "runtime_ms": 812, "engine": "numba", "truth_source": "grid_mc" }
}
```

Echoing the validated config back is deliberate — the client can see exactly what ran,
including any value Pydantic coerced or a validator overwrote (notably `horizon`).

---

## 9. The FastAPI layer

### 9.1 Routes

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET` | `/` | — | `static/index.html` |
| `GET` | `/api/defaults` | — | `SimConfig()` as JSON — replaces the Jinja injection |
| `GET` | `/api/securities` | — | Bundled tickers with date ranges, ann. vol, skew, kurtosis, div yield |
| `POST` | `/api/simulate` | `SimConfig` | `{config, result, meta}` |
| `POST` | `/api/distributions` | `SimConfig` + `n_paths` | Histogram counts + moments + sample paths |
| `GET` | `/docs` | — | OpenAPI UI, free |

### 9.2 The one rule that matters: `def`, not `async def`

> **This is the single highest-value line in this section.** FastAPI dispatches on the handler
> signature. A **`def`** handler runs in a threadpool; an **`async def`** handler runs *on the
> event loop*. A simulation is seconds of CPU-bound NumPy with no `await` in it — putting it in
> `async def` blocks the entire event loop, freezing every other request including static files
> and health checks. The app appears hung under a second concurrent user.

```python
@app.post("/api/simulate")
def simulate(cfg: SimConfig) -> dict:        # sync def -> threadpool. Correct.
    ...
```

Use `async def` only for genuinely I/O-bound handlers. `/api/defaults` and `/api/securities` are
cheap enough either way; the simulate and distributions endpoints must be `def`.

For heavier work, a threadpool still shares the GIL. Offload to a `ProcessPoolExecutor` (or
release the GIL in a native kernel — §12) when a single run exceeds a second or two.

### 9.3 Application setup

```python
"""api/app.py"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import SimConfig
from engine.simulator import run_simulation, simulate_return_distributions
from engine.empirical import Fixture

STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(title="Market Making Simulator", version="2.0")
fixture = Fixture.load()          # read the parquet once, at import


@app.get("/api/defaults")
def defaults() -> dict:
    return SimConfig().model_dump()


@app.get("/api/securities")
def securities() -> dict:
    return fixture.metadata()


@app.post("/api/simulate")
def simulate(cfg: SimConfig) -> dict:
    try:
        result, meta = run_simulation(cfg, fixture)
    except ValueError as exc:                      # e.g. replay window overruns
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"config": cfg.model_dump(), "result": result, "meta": meta}


@app.post("/api/distributions")
def distributions(cfg: SimConfig, n_paths: int = 15_000) -> dict:
    n_paths = max(1_000, min(n_paths, 60_000))
    return {"config": cfg.model_dump(),
            "result": simulate_return_distributions(cfg, fixture, n_paths)}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


# Mounted LAST: a mount at "/" shadows every route declared after it.
app.mount("/static", StaticFiles(directory=STATIC), name="static")
```

Two ordering traps: mount `StaticFiles` **after** the API routes, and load the fixture **at
import**, not per request — a parquet read per call would dominate the runtime of a fast run.

### 9.4 Error handling

Pydantic returns a structured 422 for constraint violations, naming the field. Reserve manual
`HTTPException(422)` for cross-field conditions Pydantic cannot express — the main one being a
replay window that runs past the end of a security's history, which depends on fixture contents
the schema cannot see. The message must name the ticker, the requested window, and what is
available; the front end surfaces it verbatim.

### 9.5 Streaming, and why it is optional

Compute-once-then-replay is the default. The alternative is Server-Sent Events: stream each tick
as it is computed, so the chart is genuinely live rather than a replay.

```python
@app.post("/api/simulate/stream")
async def simulate_stream(cfg: SimConfig):
    async def gen():
        for tick in run_simulation_iter(cfg, fixture):
            yield f"data: {json.dumps(tick)}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```

It is offered, not adopted, for three reasons: compute-once is deterministic end-to-end and
trivially reproducible; the animation speed becomes a pure client concern rather than a function
of server load; and a generator-based engine cannot easily be handed to a `ProcessPoolExecutor`
or a native kernel that wants the whole run at once. Take SSE only if runs grow long enough that
users need progress feedback — at which point a job-id plus a polled progress endpoint is
usually simpler than SSE anyway.

---

## 10. Return-distribution engine

A second tab answers the question the first raises: *why* do the models price differently?
Because they share the same diffusive `μ` and `σ`, but jumps fatten the tail — and since an
option payoff is **convex**, a heavier tail raises its expected value. That is exactly why
Merton prices above Black–Scholes for the same `σ`.

With empirical dynamics the tab earns a third histogram, and it is the most persuasive one: real
securities have tails that neither GBM nor a two-parameter jump model reproduces.

### 10.1 Vectorized synthetic paths

```python
def simulate_paths_vectorized(cfg, model: str, n_paths: int, rng) -> np.ndarray:
    """Simulate n_paths x (n_steps+1) prices under `model`, fully vectorized."""
    n = cfg.n_steps
    dt = cfg.T / n

    drift = (cfg.mu - 0.5 * cfg.sigma ** 2) * dt
    log_incr = drift + cfg.sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n))

    if model == "merton":
        k = np.exp(cfg.jump_mean + 0.5 * cfg.jump_std ** 2) - 1.0
        n_jumps = rng.poisson(cfg.lam * dt, size=(n_paths, n))
        # Sum of n_jumps iid N(mu_j, sigma_j^2) is N(n*mu_j, n*sigma_j^2).
        # np.sqrt(n_jumps) is 0 where n_jumps == 0, so zero-jump cells fall out
        # automatically -- no masking, no branching.
        jump = (n_jumps * cfg.jump_mean
                + np.sqrt(n_jumps) * cfg.jump_std * rng.standard_normal((n_paths, n)))
        log_incr += jump - cfg.lam * k * dt

    log_paths = np.cumsum(log_incr, axis=1)
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return cfg.S0 * np.exp(log_paths)
```

### 10.2 Moments

```python
def distribution_moments(returns: np.ndarray) -> dict:
    """Summary moments of a terminal-return sample (simple, decimal returns)."""
    r = np.asarray(returns, dtype=float)
    mean, std = float(np.mean(r)), float(np.std(r))
    if std > 1e-12:
        z = (r - mean) / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4) - 3.0)      # excess
    else:
        skew = kurt = 0.0
    return {"mean": mean, "std": std, "skew": skew, "excess_kurtosis": kurt,
            "worst": float(np.min(r)), "best": float(np.max(r)),
            "var_1pct": float(np.percentile(r, 1.0))}
```

### 10.3 Shared bins — and histogram server-side

For the histograms to be comparable they must share a bin specification. Raw min/max lets one
outlier stretch the axis and squash everything into one bar, so take the range from **robust
percentiles of the pooled sample**, padded:

```python
combined = np.concatenate(all_returns)
lo = float(np.percentile(combined, 0.3))
hi = float(np.percentile(combined, 99.7))
pad = 0.05 * (hi - lo) if hi > lo else 0.01
edges = np.linspace(lo - pad, hi + pad, n_bins + 1)      # n_bins = 70
```

The trimmed tail mass still exists in the data — the density normalization and the `var_1pct` /
`worst` statistics report it. Only the *visible axis range* is trimmed.

**Return counts, not raw samples.** The original shipped every terminal return in the JSON: at
the 60k-path cap that is 120k floats across two models, several MB uncompressed, for a chart
that renders 70 bars. Histogram server-side and ship `{edges, counts}` per model — three orders
of magnitude smaller, and the front end draws `<rect>` bars from the counts directly (§11.3).

```json
{
  "edges": [-0.31, -0.30, "... n_bins + 1 values"],
  "models": {
    "gbm":       { "counts": [3, 11, "..."], "stats": { "...": "moments" } },
    "merton":    { "counts": [9, 24, "..."], "stats": { "...": "moments" } },
    "empirical": { "counts": [7, 19, "..."], "stats": { "...": "moments" } }
  },
  "sample_paths": { "gbm": [["..."]], "merton": [["..."]], "empirical": [["..."]] },
  "n_paths": 15000
}
```

The empirical block appears only when a security is selected. Note the three draws are **not
paired** — no common random numbers — so each histogram carries independent Monte Carlo error.
Pairing the diffusion draws across GBM and Merton (reuse one `standard_normal` array, add jumps
only for Merton) would isolate the jump effect far more sharply, and is a cheap improvement
worth making.

---

## 11. Front-end architecture

Single page. No framework, no build step, no npm, no CDN, and **no charting
library** — the charts are SVG paths computed in JavaScript.

The visual design comes from `frontend/MM Simulator.dc.html`, produced separately by a
designer. That file is a Claude design-compiler document: plain HTML with inline styles and
`{{ }}` bindings, shipped alongside a JavaScript stand-in engine so the design could be
previewed on its own. The designer marked the stand-in explicitly — *"In the real build this is
data/returns.parquet."*

Porting it meant three things: replacing the stand-in with calls to this API, converting the
`{{ }}` bindings to vanilla DOM updates (the design-compiler runtime needs React, which the
no-framework constraint rules out), and collapsing the repeated inline styles into classes so
the markup stays legible. **Every colour, size, and spacing value in `static/style.css` is
lifted verbatim from the designer's file.**

### 11.1 Files

```
static/index.html    layout and DOM contract
static/app.js        controller: API calls, SVG geometry, replay, rendering
static/style.css     the design system, extracted from the designer's inline styles
static/fonts.css     @font-face for the vendored typeface
static/fonts/*.woff2 Google Sans Code, latin + latin-ext, SIL OFL 1.1
```

**The typeface is vendored, not linked.** The designer's file pulls Google Sans Code from
`fonts.googleapis.com`; that is a runtime network dependency this architecture does not accept,
so the latin subsets are served from `static/fonts/`. 179 KB on disk, of which only the ~34 KB
latin face is fetched for an English UI, because `unicode-range` gates the rest.

### 11.2 Layout

A fixed four-row page — `46px` header, `34px` preset strip, flexible body, `24px` footer — with
the body split `268px | 1fr | 296px`. `min-width: 1320px`, deliberately: this is a trading
terminal, and the designer did not draw a narrow layout. It does not respond below that width.

Left rail holds the controls, grouped CONTRACT / TRUE DYNAMICS / PRICING · MM BELIEF /
MARKET MAKING / SIMULATION. Centre holds the stat strip and the two charts, or the
distribution tab. Right rail holds the verdict, the run summary, and the fill blotter.

### 11.3 Why SVG rather than a charting library

The designer drew the charts as SVG paths and computed the geometry in JavaScript. Keeping that
is strictly better here:

- **Exact fidelity.** The charts look the way they were designed to look, not the way a
  library's defaults render.
- **One less dependency.** An earlier build vendored uPlot (48 KB); this needs nothing.
- **Trivial streaming.** Replaying a tick is `setAttribute("d", ...)` on six paths. There is no
  reconciliation, no instance lifecycle, and no chart to destroy and rebuild.
- **`viewBox` does the scaling.** Both plots are authored in a fixed `1000 × 320` coordinate
  space with `preserveAspectRatio="none"`, so responsiveness is free and there is no
  `ResizeObserver` to wire.

The cost is that axes, ticks and tooltips are hand-built. At this scale — four axis labels a
side, no tooltips in the design — that is a few lines, not a library's worth.

```javascript
function pathFor(ys, count, lo, hi) {
  if (!ys || count < 2) return "";
  const span = hi - lo || 1;
  const inner = H - 2 * PAD;
  const n = ys.length - 1;
  let s = "";
  for (let i = 0; i < count; i++) {
    const x = (i / n) * W;
    const y = PAD + inner * (1 - (ys[i] - lo) / span);
    s += (i === 0 ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2);
  }
  return s;
}

/** Trace `upper` forward then `lower` back, to fill the region between them. */
function bandFor(upper, lower, count, lo, hi) { /* ... + "Z" */ }
```

`bandFor` draws two things: the bid/ask spread band on the price chart, and the **truth
confidence band** on the P/L chart — `±1.96 · truth_grid_stderr · contracts`, drawn only in
empirical modes, because that is where the truth is estimated rather than known (§5.6).

### 11.4 The DOM contract

`app.js` addresses elements by `id`, and **every control's `id` equals its `SimConfig` field
name**. That single convention makes reading and writing the config a loop, and makes adding a
parameter a three-line change: Pydantic field, `<input id="...">`, entry in `FIELDS`.

A redesign may restyle and rearrange anything as long as these survive:

- **Config inputs** — the `FIELDS` ids, plus `speed` (client-only, never posted).
- **Segmented controls** — `.segs[data-group="option_type" | "vol_mode" | "pricing_model"]`
  containing `.seg[data-val]`. Chosen with buttons, so they live outside `FIELDS`.
- **Sliders** — `input[type=range][data-for="<field-id>"]`, which write through to their number
  input and then behave identically.
- **Mode visibility** — any element with `data-modes`, shown only when `path_model` matches.
- **Charts** — `spotPath` `bidPath` `askPath` `modelPath` `bandPath` `priceCursor`,
  `realizedPath` `edgeModelPath` `edgeTruthPath` `truthBandPath` `zeroLine` `pnlCursor`,
  `histBars` `zeroReturn`; axis containers `spotAxis` `quoteAxis` `pnlAxis`.
- **Rendered lists** — `statStrip`, `summaryRows`, `blotter`, `distRows`.
- **Readouts** — `statusText` `statusDot` `engineName` `runtimeMs` `truthSource` `tickLabel`
  `beliefLabel` `truthLabel` `matchHint` `gapValue` `verdictTitle` `verdictBody` `verdictDot`
  `avgEdgeBig` `halfSpreadBig` `horizonLabel`, and the derived notes `tDays` `jumpK` `fillNote`
  `skewNote` `seedNote` `secRange` `secStats` `empNote`.
- **Buttons** — `runBtn` `stopBtn` `distRunBtn`, `[data-preset]`, `.tabbtn[data-tab]`.

### 11.5 Live re-run

Changing any control re-runs the simulation after a 260 ms debounce, so dragging a slider feels
continuous rather than requiring a click on RUN. The debounce matters: a default run is ~12 ms
server-side, but an empirical run builds a 50k-path truth grid first and takes ~70 ms, and
firing that on every `input` event of a drag would queue dozens of requests.

### 11.6 What the front end adds beyond the earlier build

- **A fill blotter.** The design shows the last eleven trades — tick, side, premium, realized
  P/L — which is why `SimResult` carries a `fills` event log (§8.2). Watching individual
  contracts print red while the cumulative curve climbs is the clearest possible view of
  variance.
- **Per-contract mispricing** as the P/L chart's overlay readout, rather than the cumulative
  `model_vs_truth_gap`. This is the honest number: the cumulative gap is flow-dependent and
  cancels to zero under balanced flow (§6.2), whereas `avg_mispricing` does not. The designer's
  own summary row labels the cumulative one "flow-dep.".
- **A flow-skew control**, which the designer's file predates. Added in the design's visual
  language, with a warning note whenever it sits at zero — because at zero a mispriced desk
  shows no systematic loss at all, and a user who does not know that will draw exactly the wrong
  conclusion from the STEAMROLLER preset.

### 11.7 Presets

The designer's five, verbatim: `matched`, `steamroller`, `right_model`, `real_world · NVDA`,
`squeeze · GME`. **None of them set `flow_skew`**, which is a deliberate choice to leave the
parameter under manual control — so STEAMROLLER at the default `flow_skew = 0` demonstrates the
*variance* of model risk, not a loss. The verdict panel says so explicitly in that case rather
than letting the number speak for itself.

## 12. Performance, and the C++ question

### 12.1 Where the time goes

Almost all of it is in one place: **scalar normal-CDF evaluations inside the per-trade hedge
loop.**

```
expected fills     = (p_lift + p_hit) · n_steps    p_* = clip(fill_intensity·quote_size·(1±flow_skew), 0, 0.98)
delta evaluations  = expected fills · hedge_steps
ncdf per delta     = N_terms                    1 for Black-Scholes; the Merton series length

ncdf calls ≈ 2 · p · n_steps · hedge_steps · N_terms   (+ ~2·n_steps·N_terms for the marks)
```

### 12.2 Deriving `N_terms`

The Merton loop exits when `weight < 1e-15` **and** `n > λ′T + 10`, capped at 60.

**At defaults** (`λ = 1.0`, `μ_j = −0.05`, `σ_j = 0.10`, `T = 0.25`):

```
k = e^(−0.045) − 1 = −0.04400      λ′ = 0.95600      λ′T = 0.23900   ⇒ guard needs n ≥ 11
```

Poisson(0.239) pmf is `2.867e-15` at `n = 11` — still above threshold — and `5.710e-17` at
`n = 12`, where the loop breaks. **`N_terms = 12`.**

**At steamroller params** (`λ = 4.0`, `μ_j = −0.12`, `σ_j = 0.18`, `T = 0.25`):

```
k = e^(−0.1038) − 1 = −0.09859     λ′ = 3.60562      λ′T = 0.90141   ⇒ guard needs n ≥ 11
```

Weights decay more slowly: pmf is `3.687e-15` at `n = 16` and `1.955e-16` at `n = 17`, where it
breaks. **`N_terms = 17`.**

Budget **12–20 terms** for realistic parameters. The 60-term cap binds only for large `λ′T`.

### 12.3 Worked budgets

| Scenario | `n_steps` | `p` | `hedge_steps` | `N_terms` | ncdf calls |
|---|---:|---:|---:|---:|---:|
| Default, BS pricing | 250 | 0.35 | 30 | 1 | **≈ 6.3 k** |
| Default, Merton pricing | 250 | 0.35 | 30 | 12 | **≈ 69 k** |
| Busy market, BS | 250 | 0.90 | 30 | 1 | ≈ 14 k |
| Clamp ceiling, Merton | 2000 | 0.98 | 200 | 17 | **≈ 13.4 M** |

The first row is comfortably sub-second. The last is **minutes** — a request that looks hung.
The §8.1 field constraints keep users away from the ceiling, but anyone raising them must fix
the constant factor first.

**Empirical mode adds a fixed cost**: the truth grid is ~50k bootstrap paths × `round(T·252)`
steps ≈ 3.1M random draws at `T = 0.25`, built once per run. That is the dominant cost of a
*small* empirical run and is negligible in a large one — and it is a prime kernel target,
because it is a tight sequential loop over a resampling index.

### 12.4 The ladder — do not start at C++

Work down this list. Most projects never need step 3.

**Step 0 — measure.**

```bash
uv run python -X importtime -c "import engine.simulator"   # import cost
uv run python -m cProfile -s cumtime -m engine.simulator | head -40
uv run py-spy record -o profile.svg -- python -m engine.simulator   # flame graph
```

Do not skip this. The budget above is an *operation count*, which is exact; the wall-clock
conversion depends entirely on your build.

**Step 1 — algorithmic fixes, in pure Python.** These are cheap and they compound:

- **Use `math.erf`, not `scipy.stats.norm.cdf`.** SciPy's is vectorized-first; on a Python float
  it pays tens of microseconds of dispatch, broadcasting, and array-wrapping *per call*. On the
  hot path that overhead *is* the runtime. §4.1 already specifies `_ncdf`. This single change is
  worth roughly two orders of magnitude on scalar calls and removes SciPy from the dependency
  list entirely.
- **Vectorize the Merton series over `n`.** Build `σ_n`, `r_n`, `b_n` as arrays and evaluate one
  vectorized GBS instead of `N_terms` scalar calls. Turns 12–20 calls into one.
- **Batch trades.** All fills share `hedge_steps` and `T`, so a batch can be hedged as an
  `(n_trades, hedge_steps)` array. This is the biggest pure-NumPy win — but it changes RNG
  consumption order and therefore seed reproducibility. Do it deliberately and re-baseline.

**Step 2 — Numba.** `@njit` the hedge kernel. Near-C speed, no build system, source stays
Python, and `parallel=True` with `prange` releases the GIL across trades. For this project
Numba likely closes 80–90% of the gap to C++ at a fraction of the cost.

```python
from numba import njit, prange

@njit(cache=True)
def _ncdf_nb(x):
    return 0.5 * math.erfc(-x * 0.7071067811865476)      # erfc: see §4.1

@njit(cache=True, parallel=True)
def hedge_batch(paths, K, sigma, T, r, b, is_call, n_opt, m):
    """paths: (n_trades, m+1). Returns per-trade hedge P/L."""
    out = np.empty(paths.shape[0])
    dth = T / m
    growth = math.exp(r * dth)
    for i in prange(paths.shape[0]):          # GIL released across trades
        pnl = 0.0
        for j in range(m):
            s_rem = T - j * dth
            d1 = (math.log(paths[i, j] / K) + (b + 0.5 * sigma * sigma) * s_rem) \
                 / (sigma * math.sqrt(s_rem))
            carry = math.exp((b - r) * s_rem)
            delta = carry * _ncdf_nb(d1) if is_call else carry * (_ncdf_nb(d1) - 1.0)
            h = -n_opt[i] * delta
            pnl += math.exp(-r * j * dth) * h * (paths[i, j + 1] - paths[i, j] * growth)
        out[i] = pnl
    return out
```

Costs to know: a multi-second first-call JIT (mitigate with `cache=True`), a restricted Python
subset inside kernels, and opaque error messages when you stray outside it.

**Step 3 — C++.** Only for kernels that remain hot after steps 1–2.

### 12.5 What actually belongs in C++, and why

| Component | Verdict | Reasoning |
|---|---|---|
| Per-trade delta-hedge loop | **Strong** | Sequential in time, scalar, un-vectorizable within a path. The single hottest loop |
| Merton Poisson series | **Strong** | Tight scalar loop, 12–20 evaluations per delta call, called millions of times. Inlines beautifully |
| Block-bootstrap generator | **Strong** | Sequential index walk with variable-length blocks — pathological for NumPy, trivial in C++ |
| Empirical truth-grid MC | **Strong** | Millions of resampled draws in a tight loop, embarrassingly parallel |
| **Convert pricer (§13)** | **Strongest** | Two *coupled* lattices, per-node constraint checks, inherently sequential backward induction. The best case in the project |
| Tree / Crank–Nicolson solvers | **Strong** | The time loop cannot be vectorized. NumPy vectorizes space but pays interpreter overhead per step |
| LSM Monte Carlo (soft call) | **Strong** | Per-timestep regression, sequential, heavy |
| FastAPI layer | **No** | I/O bound. Zero gain |
| Fixture loading, pandas munging | **No** | Library-bound; already C underneath |
| Vectorized distribution simulator | **No** | Already NumPy/BLAS. Maybe 2–4× from avoiding temporaries — not worth it |
| Closed-form GBS over arrays | **No** | NumPy is already near-C |

**The under-appreciated argument is threading, not raw speed.** The GIL serializes parallel
hedge simulations in pure Python. A C++ kernel releases the GIL and the work is *embarrassingly
parallel* — across trades within a run, across seeds in a sweep, across grid points in the
truth-grid build. On an 8-core machine that is often a larger multiple than the single-thread
speedup, and it is unavailable at any price in pure CPython.

**Python 3.13 changes this calculus.** The free-threaded build (PEP 703, `python3.13t`) removes
the GIL, so pure-Python and Numba threads can genuinely run in parallel. Since this repo targets
3.13, benchmark the free-threaded interpreter before writing any C++ — it may deliver the
parallelism argument without leaving Python. Caveats: single-thread performance is somewhat
lower, and C extensions must opt in.

### 12.6 A worked nanobind kernel

Prefer **nanobind** over pybind11 for new work: smaller binaries, substantially faster compiles,
better NumPy interop, and a cleaner GIL API. Reach for Rust + PyO3 instead if CMake is
unwelcome — the performance is comparable and the toolchain is friendlier.

```cpp
// src/kernels/hedge.cpp
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <cmath>

namespace nb = nanobind;
using Arr = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using OutArr = nb::ndarray<double, nb::c_contig, nb::device::cpu>;

static inline double ncdf(double x) { return 0.5 * std::erfc(-x * M_SQRT1_2); }

void hedge_batch(Arr paths, OutArr out, double K, double sigma, double T,
                 double r, double b, bool is_call, Arr n_opt, size_t m) {
    const size_t n_trades = paths.shape(0);
    const size_t stride   = paths.shape(1);
    const double dth      = T / static_cast<double>(m);
    const double growth   = std::exp(r * dth);

    // Release the GIL for the whole compute. This is the point of the exercise:
    // Python threads can now run this kernel genuinely in parallel.
    nb::gil_scoped_release release;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_trades; ++i) {
        const double* p = paths.data() + i * stride;
        double pnl = 0.0;
        for (size_t j = 0; j < m; ++j) {
            const double s_rem = T - static_cast<double>(j) * dth;
            const double sq    = sigma * std::sqrt(s_rem);
            const double d1    = (std::log(p[j] / K) + (b + 0.5 * sigma * sigma) * s_rem) / sq;
            const double carry = std::exp((b - r) * s_rem);
            const double delta = is_call ? carry * ncdf(d1) : carry * (ncdf(d1) - 1.0);
            const double h     = -n_opt(i) * delta;
            pnl += std::exp(-r * static_cast<double>(j) * dth)
                 * h * (p[j + 1] - p[j] * growth);
        }
        out(i) = pnl;
    }
}

NB_MODULE(_kernels, m) {
    m.def("hedge_batch", &hedge_batch,
          nb::arg("paths"), nb::arg("out"), nb::arg("K"), nb::arg("sigma"),
          nb::arg("T"), nb::arg("r"), nb::arg("b"), nb::arg("is_call"),
          nb::arg("n_opt"), nb::arg("m"));
}
```

`std::erfc(-x * M_SQRT1_2)` mirrors the Python `_ncdf` exactly — see §4.1 for why the `erf`
form is not acceptable here. Keeping the two formulations byte-identical is what makes the
kernel-vs-Python equivalence test in §16.3 meaningful; if they differ, that test starts
failing for reasons that have nothing to do with the kernel.

Note also that `fastmath` / `-ffast-math` is deliberately **not** enabled anywhere in this
project. It permits reassociation and flushes denormals, which changes results in exactly the
far tail this section is about — and it would make the equivalence test unreproducible across
compilers.

Build with scikit-build-core so `uv build` and `pip install .` just work:

```toml
# pyproject.toml
[build-system]
requires = ["scikit-build-core>=0.9", "nanobind>=2.0"]
build-backend = "scikit_build_core.build"

[tool.scikit-build]
minimum-version = "0.9"
build-dir = "build/{wheel_tag}"
wheel.packages = ["engine", "api"]
```

```cmake
# CMakeLists.txt
cmake_minimum_required(VERSION 3.20)
project(mm_simulator LANGUAGES CXX)

find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP)

nanobind_add_module(_kernels STABLE_ABI NB_STATIC src/kernels/hedge.cpp)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_kernels PRIVATE OpenMP::OpenMP_CXX)
endif()
target_compile_features(_kernels PRIVATE cxx_std_17)
install(TARGETS _kernels LIBRARY DESTINATION engine)
```

`STABLE_ABI` builds against the limited API so one wheel covers many Python versions —
worth it the moment you distribute anything. On macOS, Apple Clang ships without OpenMP;
`brew install libomp` or accept the single-threaded path, which the `if(OpenMP_CXX_FOUND)` guard
handles.

**Always keep the pure-Python path.** The native kernel is an optimization, not a dependency:

```python
try:
    from engine import _kernels
    HAVE_KERNELS = True
except ImportError:
    HAVE_KERNELS = False        # fall back to NumPy/Numba; report in meta.engine
```

Report which path ran in the response `meta`, so a performance question is never a guess.

---

## 13. Convertible bonds (Phase 2)

A designed extension, not part of the initial build. A convert is a corporate bond with an
embedded option to convert into a fixed number of the issuer's shares — so it sits exactly on
the boundary between credit and equity, and it makes the model-risk lesson *richer*, because
now the vol assumption, the credit spread, the borrow cost, the issuer's call policy, and the
rate curve are **all** assumptions that can be wrong.

### 13.1 Instrument model

```python
@dataclass(frozen=True)
class Convertible:
    face: float = 1000.0                 # par
    coupon_rate: float = 0.02            # annual
    coupon_freq: int = 2                 # payments per year
    maturity: float = 5.0                # years
    conversion_ratio: float = 20.0       # shares per bond
    # conversion_price = face / conversion_ratio

    # Issuer call. Soft call = callable only if S > trigger x conversion_price
    # for `soft_call_m` of the last `soft_call_n` trading days -> PATH DEPENDENT.
    call_schedule: tuple = ()            # ((start_yr, end_yr, call_price), ...)
    soft_call_trigger: float = 1.30
    soft_call_m: int = 20
    soft_call_n: int = 30

    put_schedule: tuple = ()             # ((year, put_price), ...)
    contingent_conv_trigger: float = 0.0 # CoCo; 0 disables

    credit_spread: float = 0.03          # flat s over r
    recovery_rate: float = 0.40
```

`parity = conversion_ratio × S` and `premium = (price − parity) / parity` are the quantities a
convert desk actually quotes on, and they belong on the UI in place of bid/ask-in-dollars.

### 13.2 Tsiveriotis–Fernandes

The industry baseline. The insight: a convert's value has two components with **different
credit exposure**. If the holder converts, they receive equity — which is not subject to issuer
default. If they hold to maturity for cash, they are an unsecured creditor. So split:

```
V     = total convertible value
V_cb  = the "cash-only" part — coupons and redemption, discounted at r + s
V_eq  = V − V_cb, the equity part, discounted at r
```

Two coupled PDEs on the same grid:

```
∂V/∂t    + ½σ²S²·∂²V/∂S²    + (r−q)S·∂V/∂S    − r·V    − s·V_cb = 0
∂V_cb/∂t + ½σ²S²·∂²V_cb/∂S² + (r−q)S·∂V_cb/∂S − (r+s)·V_cb      = 0
```

Solved by backward induction on a CRR tree or a Crank–Nicolson grid, applying constraints at
every node **in order**:

```
1. roll back        V = disc · (p·V_up + (1−p)·V_dn) + coupon_if_due
2. issuer call      if callable now:  V = min(V, max(call_price, parity))
3. investor put     if puttable now:  V = max(V, put_price)
4. conversion       V = max(V, parity)
```

Order matters and is the classic source of wrong prices: the issuer calls *before* the holder
decides, and the holder may always convert in response to a call — which is why step 2 takes
`max(call_price, parity)` rather than `call_price`.

The `V_cb` lattice carries the same rollback but at `r + s`, and is **zeroed wherever the holder
converts** (converted value is equity, hence credit-free) and set to the call/put cash amount
wherever those bind.

```python
def tf_price(cv: Convertible, S0, sigma, r, q, n_steps=500):
    """Tsiveriotis-Fernandes on a CRR tree. Returns (value, delta, parity)."""
    dt = cv.maturity / n_steps
    u = math.exp(sigma * math.sqrt(dt)); d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc_r = math.exp(-r * dt)
    disc_s = math.exp(-(r + cv.credit_spread) * dt)

    S = S0 * u ** np.arange(-n_steps, n_steps + 1, 2)      # terminal nodes
    parity = cv.conversion_ratio * S
    V = np.maximum(parity, cv.face)                        # convert or redeem
    V_cb = np.where(parity > cv.face, 0.0, cv.face)        # equity part is credit-free

    for i in range(n_steps - 1, -1, -1):
        S = S0 * u ** np.arange(-i, i + 1, 2)
        parity = cv.conversion_ratio * S

        # Blended discounting: the equity part at r, the cash part at r + s.
        V_cb = disc_s * (p * V_cb[1:] + (1 - p) * V_cb[:-1])
        V_eq = disc_r * (p * (V[1:] - V_cb_prev_up(V, V_cb)) + ...)   # see note
        V = V_eq + V_cb

        t = i * dt
        if _coupon_due(cv, t):
            c = cv.face * cv.coupon_rate / cv.coupon_freq
            V += c; V_cb += c

        call = _call_price(cv, t)                          # None if not callable
        if call is not None:
            trigger = np.maximum(call, parity)
            hit = V > trigger
            V = np.where(hit, trigger, V)
            V_cb = np.where(hit & (parity < call), call, V_cb)

        put = _put_price(cv, t)
        if put is not None:
            hit = V < put
            V = np.where(hit, put, V); V_cb = np.where(hit, put, V_cb)

        conv = parity > V                                  # holder converts
        V = np.where(conv, parity, V)
        V_cb = np.where(conv, 0.0, V_cb)                   # credit-free once converted

    delta = ...                                            # from the first two levels
    return V[0], delta, cv.conversion_ratio * S0
```

The `V_eq` rollback line is written schematically: implementations track `V` and `V_cb` and
recover `V_eq = V − V_cb` at each step, discounting the two components separately. Getting this
bookkeeping right is the whole implementation, and it is exactly the kind of tight sequential
lattice work that argues for a C++ kernel (§12.5).

### 13.3 Known weaknesses — state them, do not hide them

- **The split is somewhat arbitrary.** TF's decomposition has no rigorous no-arbitrage
  derivation; it is a well-behaved heuristic.
- **A constant credit spread mis-prices materially.** Empirical work finds a *moving-average*
  spread performs substantially better
  ([Springer JDHF](https://link.springer.com/article/10.1057/jdhf.2008.7)).
- **The binomial implementation has documented pathologies** — see the critical analysis in
  [arXiv 1111.2683](https://arxiv.org/pdf/1111.2683).
- **The rigorous alternative is AFV** (Ayache–Forsyth–Vetzal, 2003): model default explicitly
  with a hazard rate `λ(S)`, typically `λ(S) = λ₀·(S/S₀)^{−α}`, with partial default of the
  stock. More faithful, more work, and the natural Phase 2b.

### 13.4 Soft call is genuinely path-dependent

A soft call triggers only if the stock closed above the trigger for `m` of the last `n` days.
That is a lookback condition, so the value is **not** a function of `(S, t)` alone and a plain
tree is insufficient. Three options, in increasing fidelity:

1. **Ignore the lookback** — treat the call as hard once `S > trigger`. Fastest, and
   overestimates the call's bite.
2. **Augment the state** with a counter of qualifying days. Correct, and multiplies the lattice
   size by `n`.
3. **Longstaff–Schwartz Monte Carlo** with the counter in the regression basis. Handles CoCo and
   make-whole naturally; costs a per-timestep regression.

Start at (1), document the bias, and move to (3) when converts become a real workstream.

### 13.5 Greeks a convert desk actually uses

Beyond delta: **rho** (rates), **credit delta / spread duration** (`∂V/∂s`), **vega**, and
**omicron** (`∂V/∂` borrow cost). The canonical trade is **convertible arbitrage** — long the
convert, short `Δ` shares, hedge credit with CDS or an asset swap, and capture the cheapness
plus gamma. Its P/L decomposition is the natural convert analogue of the three-curve chart in
§1.5, and reusing that visual is what makes this tab feel like the same product rather than a
bolted-on second app.

### 13.6 The data problem, and why the MVP sidesteps it

There is **no free structured source of convertible bond terms**. Terms live in SEC EDGAR
prospectuses (424B, 8-K, indenture exhibits) as prose — extracting them is an NLP project in
itself. [FINRA TRACE](https://www.finra.org/sites/default/files/TRACE_Overview.pdf) carries real
transaction prices for TRACE-eligible corporates including converts, free but delayed on FINRA's
site and bulk only via WRDS. The **CWB** and **ICVT** ETFs publish daily holdings, which is the
practical free way to bootstrap a universe with CUSIPs and weights. Everything comprehensive
(Bloomberg, Refinitiv, ICE, FactSet) is paid.

**So the MVP is a parameterized convert**, consistent with this document's no-market-data
stance: the user enters terms — or picks a preset hand-entered from an EDGAR filing — the
underlying path comes from the same four models including the bundled empirical securities, and
the credit spread is an input. That is enough to run the entire model-risk experiment.

### 13.7 Phasing

| Phase | Scope | Gate to proceed |
|---|---|---|
| **2a** | TF on a CRR tree, hard call, flat spread, parameterized terms | Prices a vanilla convert within ~0.5% of a published example |
| **2b** | Soft call via augmented state; moving-average credit spread | Reproduces the call-bite effect on a known deal |
| **2c** | AFV hazard-rate model; credit greeks; convert-arb P/L decomposition | Delta and credit delta stable under grid refinement |
| **2d** | Real deal terms hand-entered from EDGAR; optional TRACE price comparison | Only if converts become a real workstream |

---

## 14. Known quirks & design traps

Catalogued so a builder does not trip over them — or "fix" them by accident.

### Carried over and still true

- **`quote_size` scales two things** — fill *probability* (`p = clip(fill_intensity ·
  quote_size, …)`) and fill *size*. Doubling it roughly quadruples expected volume. Decouple
  them if you want independent knobs.
- **Hedge-step discounting uses a left-point convention.** The step's cash is generated at
  `t_{j+1}` but discounted at `e^{−r·t_j}`. This is the left-point Riemann–Stieltjes convention
  and converges to the same Itô integral as `dth → 0`; the per-step discrepancy is a factor of
  `e^{r·dth}` ≈ 1.000167 at `r = 0.02`, `dth = 0.25/30`. A discretization choice, not an error —
  but it is why the last digits differ from a textbook formula.
- **`expected_spread_capture` and `final_edge_model` are identical by construction.**
  `edge_model` accumulates exactly `half_spread × quote_size` per fill, so it always equals
  `total_contracts × half_spread`. Displaying both reads as corroboration but is a tautology.
  Useful as a test invariant; misleading as two independent readouts.
- **A Merton-pricing MM has perfect parameter knowledge** (§6.1). "Right model" means "right
  model *and* right calibration."
- **Distribution draws are not paired** — no common random numbers across GBM/Merton/empirical,
  so each histogram carries independent MC error (§10.3).

### New with empirical dynamics

- **The dividend double-count trap** (§5.2) is the most dangerous item on this page, because it
  produces a plausible wrong answer rather than an error. `auto_adjust=False`, use `Close`.
- **`historical_replay` ignores the seed for the spine.** Same `(security, start_date,
  n_steps)` ⇒ identical price path regardless of seed. The seed still drives fills. Surface it
  in the UI or users will think seeding is broken.
- **Replay near the end of the data silently falls back.** A contract traded close to the series
  end has no full subsequent window to hedge along, so the engine must use a bootstrap draw
  instead. **Count these and report the count in the summary** — a run where 40% of fills were
  fallback-hedged is telling a different story than the user thinks.
- **`horizon` is overwritten, not validated, in empirical modes** (§5.5). The config echoed back
  will not match what was posted. That is why the response echoes the validated config.
- **The truth grid is only valid for the config that built it.** It is keyed on
  `(security, T, r, q, option_type, block_len, vol_mode)`. Cache on that exact tuple or you will
  serve a stale grid — a silent, hard-to-spot error.
- **Grid interpolation degrades outside `|ln(S/K)| > 0.6`.** A run whose spine wanders far from
  the strike will extrapolate. Either widen the grid, clamp and flag, or fall back to a direct
  MC for out-of-range ticks. Do not silently extrapolate a spline.
- **The MC truth floors at exactly zero in the deep tail; Black–Scholes does not.** Once no
  sampled path finishes in the money the estimate is `0.0`, not a small positive number. So
  `edge_truth` is biased for contracts far from the strike, and the bias is one-sided. Widen
  the grid or raise `n_paths` if you care about the wings; do not compare a zero against a
  closed-form price and conclude the model is mispriced.
- **"Fat tails ⇒ options cost more" is false, and the simulator will show you.** At *matched*
  variance, excess kurtosis moves probability mass out of the shoulders and into both the centre
  and the far tails. Measured on the bundled fixture at `T = 0.25`, both rescaled to 30 vol:

  | `S/K` | Black–Scholes (30 vol) | TLT (exkurt ≈ 0.7) | GME (exkurt ≈ 11) |
  |---|---:|---:|---:|
  | 0.75 | 0.1551 | 0.1949 | **0.7114** |
  | 1.00 | 6.3372 | 5.6314 | **5.0721** |

  GME's 25%-OTM call is **3.6× TLT's and 4.6× flat-vol Black–Scholes**, while its at-the-money
  sits **below** both. That is a volatility smile emerging from real data with no smile model
  anywhere in the code — and it means a Black–Scholes desk is mispriced in *both directions at
  once*: too cheap on the wings, too rich at the money. Whether the mismatched run makes or
  loses money therefore depends on **where the strike sits**, which is a sharper lesson than
  "jumps are bad."
- **Empirical skew and kurtosis are sample statistics on ~5,000 daily observations.** They carry
  real standard errors, especially kurtosis. Do not present them as ground truth.
- **Block bootstrap with `block_len = 1` is the IID bootstrap.** That is a feature (§5.4), but
  make sure the UI says so rather than presenting `1` as an ordinary parameter value.

### FastAPI / front-end

- **`async def` on a CPU-bound endpoint blocks the whole event loop** (§9.2). The single most
  consequential mistake available in this stack.
- **Mount `StaticFiles` after the API routes**; a mount at `/` shadows everything declared after
  it.
- **A band path must trace one series forward and the other backward.** Emitting both in the
  same direction produces a bow-tie rather than a filled region. `bandFor` walks `lower` in
  reverse for exactly this reason.
- **Dragging a slider fires `input` continuously.** Without the 260 ms debounce in §11.5, an
  empirical run (~70 ms server-side, dominated by the truth grid) queues dozens of requests.

---

## 15. Build guide

Build bottom-up. Each stage has a milestone to verify before moving on — errors in the pricers
or the compensator are invisible until they surface as a subtly wrong P/L that you will
misattribute to model risk.

### Stage 1 — `engine/pricing.py`

Implement `_ncdf`, `_npdf`, `_d1_d2`, `gbs_price`, `gbs_delta`, `gbs_greeks`, `merton_price`,
`merton_delta`, `PricingModel`.

**Milestone.** At `S = K = 100`, `r = 0.02`, `σ = 0.20`, `T = 0.5`:

- **Generalized put–call parity:** `C − P − (S·e^{−qT} − K·e^{−rT}) ≈ 0` to ~1e-12, for
  `q ∈ {0, 0.02, 0.05}` and for **both** models.
- **Merton ≥ BS** for the same `σ` (convexity plus fat tails add value).
- **`λ = 0` collapse:** `merton_price(..., lam=0) == gbs_price(...)` exactly.
- **Delta bounds:** call delta ∈ `[0, e^{−qT}]`, put delta ∈ `[−e^{−qT}, 0]`, both models.
- **Degenerate limits:** `T = 0` returns intrinsic; `gbs_delta(S=110, K=100, T=0, "call") = 1.0`.

### Stage 2 — `engine/paths.py`

Implement the GBM and Merton generators.

**Milestone — the compensator test.** Simulate many Merton paths with a large `λ` and check

```
mean(S_T) ≈ S_0 · exp(μ · T)
```

within Monte Carlo error. The single most valuable test in the project (§4.4).

### Stage 3 — trade realization

Implement `simulate_option_life` and `realize_trade_pnl`.

**Milestone — the expectancy test.** Fix a matched config (BS pricing, GBM path) and call
`realize_trade_pnl` a few thousand times with `side="sell"`, `premium = fair + half_spread`. The
mean converges to `half_spread × qty`, with sample standard deviation shrinking roughly as
`1/√hedge_steps`. Repeat with `side="buy"` at `premium = fair − half_spread` — same answer. If
the mean is off by a drift-shaped amount, the financing factor `growth = exp(r·dth)` is missing
or misapplied.

### Stage 4 — `engine/empirical.py`

Run `scripts/build_history.py` once, commit the fixture, then implement the loader,
`block_bootstrap`, and `build_truth_grid`.

**Milestone.**
- Fixture round-trips: `securities.json` counts match the parquet row counts per ticker.
- Bootstrap sanity: with `block_len = 1`, the resampled series' mean and variance match the
  source within MC error; with `block_len = 20`, lag-1 autocorrelation of **squared** returns is
  materially higher than under `block_len = 1` — that is volatility clustering surviving, and it
  is the whole point of using blocks.
- **Martingale check on the risk-neutral transform:** `mean(exp(x̂)) ≈ exp((r − q)·dt)` to ~1e-12.
  This is a direct algebraic identity, so it should be near-exact, not merely close.
- **Grid sanity:** with the empirical returns replaced by synthetic i.i.d. normals of matching
  variance, `build_truth_grid` must reproduce the Black–Scholes price across the moneyness range
  to within MC standard error. This validates the entire grid pipeline against a known answer.

### Stage 5 — the engine

Implement `run_simulation`, `finalize_summary`, `max_drawdown`.

**Milestone.** All arrays have length `n_steps + 1`; every value finite;
`edge_model[-1] == total_contracts × half_spread` to floating-point tolerance (exact by
construction); `contracts[-1] == fills_buy[-1] + fills_sell[-1]`.

### Stage 6 — distributions

Implement `simulate_paths_vectorized`, `distribution_moments`, server-side histogramming.

**Milestone.** GBM terminal returns are log-normal, hence mildly *right*-skewed — not zero. At
`σ = 0.20`, `T = 0.25` the analytic values are

```
skew   = (e^{σ²T} + 2)·√(e^{σ²T} − 1)                 = 0.3018
exkurt = e^{4σ²T} + 2e^{3σ²T} + 3e^{2σ²T} − 6         = 0.1623
```

so your Monte Carlo should land near `+0.30` and `+0.16`. Merton with `μ_j < 0` must show
clearly *negative* skew and substantially higher excess kurtosis. The empirical histogram for
`GME` or `NVDA` should dwarf both in kurtosis — if it does not, the fixture is wrong.

### Stage 7 — FastAPI

Implement the schemas, routes, and validators.

**Milestone.** `POST /api/simulate` with `{}` returns a full default run.
`{"n_steps": "abc"}` returns a **422 naming `n_steps`** — not a 500, and not a silent default.
`{"path_model": "historical_replay"}` without a `security` returns 422 with a readable message.
A replay window overrunning the data returns 422 naming the ticker and the available range.

### Stage 8 — front end

Build `index.html`, `style.css`, `app.js`, and vendor the typeface into `static/fonts/`.

**Milestone.** Controls prefill from `/api/defaults`; the security dropdown populates from
`/api/securities`; mode-dependent controls show and hide correctly; `horizon` locks in empirical
modes; Run animates both charts; the spread band renders (check band index order); the stat
strip updates live; all four presets run end-to-end; the distributions tab lazy-loads and sizes
correctly.

### Stage 9 — optional acceleration

Only after profiling. Apply §12.4 in order and re-run the whole validation suite at each step —
especially the Stage 3 expectancy test, which is the one that catches a subtly wrong kernel.

---

## 16. Validation suite

The original shipped `__main__` smoke tests. Promote them to real tests.

### 16.1 The acceptance test

**The 40-seed expectancy check is the acceptance test for the whole engine.** Matched models,
`fill_intensity = 0.9` (≈ 450 contracts per run, ~18,000 contracts across 40 seeds), and the
mean `avg_realized_edge` should land close to the quoted `half_spread = 0.15`. It will not be
exact — discrete hedging leaves residual variance and 40 seeds is a modest sample — but a mean
systematically far from 0.15, or negative, means something upstream is wrong. Work backwards
through the Stage 1–3 milestones.

```python
def test_expectancy_matched():
    edges = []
    for s in range(40):
        cfg = SimConfig(path_model="gbm", pricing_model="black_scholes",
                        fill_intensity=0.9, seed=s)
        edges.append(run_simulation(cfg, fixture)[0]["summary"]["avg_realized_edge"])
    assert abs(np.mean(edges) - 0.15) < 0.02
```

### 16.2 Matched vs mismatched, at a glance

**The comparison only works with one-sided flow.** At `flow_skew = 0` a mismatched desk shows
no systematic edge loss at all — see the box in §6.2. Set `flow_skew ≥ 0.5` before drawing any
conclusion about expected P/L.

| Statistic | Matched | Mismatched, `flow_skew = 0` | Mismatched, `flow_skew = 1` |
|---|---|---|---|
| `avg_realized_edge` | ≈ `half_spread` | ≈ `half_spread` — **unharmed** | Deeply negative |
| `model_vs_truth_gap` | 0 exactly | ≈ 0, high variance | Materially positive |
| `pnl_step_vol` | Small | Blown out | Blown out |
| `max_drawdown` | Shallow | Deep | Deepest |

Two diagnostics if this does not reproduce. If `model_vs_truth_gap` is **exactly** 0 in the
mismatched case, the two pricers are not actually differing — check that `_truth_pricer`
branches on `path_model` and `_mm_pricer` on `pricing_model`, not the same field twice. If it
is *near* zero with large variance, that is not a bug: it is the balanced-flow cancellation, and
you need `flow_skew`.

### 16.3 The full suite

**Pricing** — `test_put_call_parity` across a moneyness × maturity × `q` grid, both models ·
`test_merton_reduces_to_bs` (`lam=0`, and `sigma_j=0`) · `test_merton_ge_bs` across a parameter
grid · `test_greeks_vs_finite_difference` (delta, gamma, vega against bumped prices) ·
`test_deep_otm_precision` (the `erfc` formulation in the far tail).

**Paths** — `test_compensator` (`E[S_T] = S₀e^{μT}`, fixed seed, generous tolerance) ·
`test_gbm_moments` against analytic log-normal skew/kurtosis.

**Empirical** — `test_martingale_after_transform` (~1e-12) ·
`test_block_bootstrap_preserves_clustering` (lag-1 autocorrelation of squared returns) ·
`test_iid_bootstrap_destroys_clustering` (the negative control — it should *fail* to preserve
it) · `test_truth_grid_recovers_bs` (feed synthetic normals, recover Black–Scholes) ·
`test_replay_window_bounds` (overrun raises, does not truncate) ·
`test_fallback_count_reported` (near-end replay reports its fallback count).

**Engine** — `test_expectancy_matched` (above) · `test_array_lengths_and_finiteness` across
configs · `test_edge_model_is_exact` (`edge_model[-1] == contracts × half_spread`) ·
`test_seed_determinism` (same config twice identical; different seed differs) ·
`test_replay_spine_seed_independent` (the §14 quirk, asserted).

**API** — `test_malformed_payload_422` over a table of bad inputs, each asserting the status and
the named field · `test_extra_field_rejected` (`extra="forbid"`) ·
`test_horizon_overwritten_in_empirical` · `test_config_echo_matches_validated`.

**Kernels** (if built) — `test_kernel_matches_python` on identical inputs to ~1e-10. This is
non-negotiable: a fast wrong answer is worse than a slow right one.

---

## 17. Repo layout & running it

### 17.1 Layout

```
MM Simulator/
├── pyproject.toml
├── CMakeLists.txt              # only if native kernels are built
├── architecture.md
├── README.md
├── main.py                     # entry point -> uvicorn
├── data/
│   ├── returns.parquet         # committed fixture (~200 KB)
│   └── securities.json         # committed metadata
├── scripts/
│   └── build_history.py        # DEV ONLY; regenerates the fixture
├── api/
│   ├── __init__.py
│   ├── app.py                  # FastAPI routes, StaticFiles
│   └── schemas.py              # Pydantic v2 models
├── engine/
│   ├── __init__.py
│   ├── pricing.py              # GBS + Merton + PricingModel
│   ├── paths.py                # GBM / Merton generators
│   ├── hedging.py              # delta-hedged realization of one trade
│   ├── empirical.py            # fixture, bootstrap, truth grid
│   ├── simulator.py            # tick loop, orchestration, summary
│   └── converts.py             # Phase 2
├── src/kernels/
│   └── hedge.cpp               # optional nanobind kernel
├── static/
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   ├── fonts.css               # @font-face for the vendored typeface
│   └── fonts/*.woff2           # Google Sans Code, latin subsets, SIL OFL 1.1
└── tests/
    ├── test_pricing.py
    ├── test_paths.py
    ├── test_empirical.py
    ├── test_engine.py
    └── test_api.py
```

### 17.2 Dependencies

```toml
[project]
name = "mm-simulator"
version = "2.0.0"
requires-python = ">=3.13"
dependencies = [
    "fastapi>=0.115",
    "uvicorn[standard]>=0.32",
    "pydantic>=2.9",
    "numpy>=2.1",
    "pyarrow>=17.0",          # parquet fixture
]

[dependency-groups]
dev = [
    "pytest>=8.3",
    "httpx>=0.27",            # FastAPI TestClient
]
# Fixture generation ONLY. Kept out of `dev` so the ordinary test path never
# pulls pandas, and so nothing can accidentally import yfinance at runtime.
fixture = [
    "yfinance>=0.2.40",
    "pandas>=2.2",
]
```

**No SciPy.** The `math.erf` formulation of §4.1 removes the only dependency on it, and it was
the performance problem in the first place. **No Plotly.** **No Jinja.** `yfinance` and `pandas`
are dev-only — they run once to build the fixture and are never imported at runtime.

### 17.3 Running

```bash
uv sync                                   # runtime deps
uv sync --group dev                       # + pytest, httpx

uv run main.py                            # http://127.0.0.1:5001 · docs at /docs
uv run uvicorn api.app:app --reload --port 5001   # equivalent

uv run pytest                             # 441 tests

uv sync --group fixture                   # only to regenerate the history
uv run python scripts/build_history.py
```

Add `numba` and `py-spy` yourself if and when §12 says you need them — measure first.

`main.py` as the entry point:

```python
import uvicorn


def main() -> None:
    uvicorn.run("api.app:app", host="127.0.0.1", port=5001, reload=True)


if __name__ == "__main__":
    main()
```

Port **5001**, not 5000 — macOS AirPlay Receiver binds 5000. `--reload` is for development only.

---

## 18. Suggested experiments

**1. Matched baseline** — Black-Scholes pricing, GBM path. Several seeds.
*Expect:* `avg_realized_edge` sits on the quoted `half_spread`; equity climbs steadily with
small variance; `model_vs_truth_gap ≈ 0`. This is what clean spread capture looks like.

**2. Steamroller** — Black-Scholes pricing, Merton path, `λ = 4`, `jump_mean = −0.12`.
*Expect:* `edge_model` still climbs at the full half-spread — the MM thinks it is printing money
— while `edge_truth` sags and realized equity gets gapped. The gap between the two dotted lines
*is* the mispricing, in dollars.

**3. Right model, jumpy world** — Merton pricing, Merton path.
*Expect:* quotes and hedges account for jumps; `edge_model ≈ edge_truth`; realized edge restored
toward the half-spread. Compare the absolute quote level to experiment 2 — the Merton quote is
*higher*, which is the compensation for tail risk.

**4. Over-cautious** — Merton pricing, GBM path.
*Expect:* the MM prices jumps that never arrive. `edge_model > edge_truth` in the *other*
direction: giving up edge by overcharging for absent risk. Model risk is two-sided.

**5. Hedge frequency** — vary `hedge_steps` from 2 to 200 in a matched config.
*Expect:* the realized curve is noticeably noisier at low values and tightens at high ones;
`pnl_step_vol` falls roughly as `1/√hedge_steps`. Isolates discrete-hedging error from model
error.

**6. Spread vs risk** — widen `half_spread` in the steamroller config until realized turns
positive. *Expect:* you can price your way out of model risk, but the cushion required is large.
A desk that cannot model the tail must charge for it, and this measures how much.

### Empirical experiments — the new ones

**7. Reality vs both models** — `historical_bootstrap` on `NVDA`, `vol_mode = "actual"`,
Black-Scholes pricing. *Expect:* realized P/L worse than the steamroller preset. Real earnings
gaps arrive with a frequency and magnitude no two-parameter jump model reproduces. Then switch
to Merton pricing and observe that it helps but does not close the gap — **the world is not
Merton either.** This is the most honest lesson the app teaches.

**8. Shape vs level** — the same `NVDA` run under `vol_mode = "rescale"`, so empirical returns
are scaled to the `σ` slider. *Expect:* much of the damage disappears. What remains is
attributable to *shape* — skew, kurtosis, clustering — rather than to the MM simply using the
wrong vol number. This cleanly separates two things usually conflated.

**9. Clustering matters** — the same seed and security at `block_len = 1` (IID) and
`block_len = 20`. *Expect:* the terminal-return histograms are nearly identical while realized
P/L variance and max drawdown are materially worse under blocks. **Path dependence, not just
tail fatness, is what hurts a hedger** — a point the distribution tab alone cannot make.

**10. The squeeze** — `historical_replay` on `GME` from `2020-11-02`. *Expect:* a delta hedge
that fails spectacularly. Watch `avg_edge` and check the fallback-hedge count in the summary
(§14) before drawing conclusions.

**11. Calm contrast** — the same configuration on `GLD` or `TLT`. *Expect:* results close to the
matched GBM baseline. Not every real market punishes a Black-Scholes desk — which is precisely
why model risk has to be measured per underlying rather than assumed.

**12. Estimation error is real** — rerun any empirical config with different seeds and watch
`truth_grid_stderr` and the `edge_truth` confidence band. *Expect:* the truth line moves. When
the model is unknown, even the benchmark has error bars — and knowing how wide they are is part
of the job.

---

*Educational simulator. Simplified fills, a single strike and maturity, discrete hedging, and no
transaction costs. Not trading or investment advice.*
