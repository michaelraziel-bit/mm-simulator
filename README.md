# Market Making Simulator

An options market maker has to quote a two-sided market before anyone tells it how the
underlying really moves. This app separates those two things. You choose the model the desk
prices and hedges with, and, independently, the process that actually drives the price. When
the two disagree, the app shows what the disagreement costs in dollars, tick by tick.

The result it exists to demonstrate is narrow and easy to get wrong: a desk running the wrong
model can look healthy for a long time, and the thing that decides whether it stays healthy is
not the size of the pricing error.

![The simulation tab: Black-Scholes quoting into a world with jumps](docs/ui-steamroller.jpg)

Above, the desk prices Black-Scholes into a Merton jump-diffusion world and clients only lift
the ask. The desk believes it banked `+28.95` of spread. It realized `-735.91`.

[`architecture.md`](architecture.md) is the full specification: the mathematics, the
derivations, the design decisions, and what each one cost or bought. This file covers running
the app and reading what it shows you.

## Quick start

You need Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run main.py
```

Open <http://127.0.0.1:5001>. The app runs a simulation as soon as it loads, so there is
nothing to configure first. Interactive API docs are at `/docs`.

Port 5001 rather than 5000, because macOS AirPlay Receiver binds 5000.

There are no API keys, no network calls at runtime, no build step, and no npm. Price history
ships as a committed parquet fixture. The charts are SVG paths computed in `static/app.js`,
with no charting library, and the typeface is vendored into `static/fonts/`.

## Your first three runs

The five preset buttons across the top set every field at once. Work through the first three in
order and the whole point of the app lands in about two minutes.

1. Click **MATCHED**. The desk prices Black-Scholes and reality is geometric Brownian motion,
   so the model is exactly right. Watch the blue realized P/L curve climb and track the dashed
   truth curve. The verdict panel on the right reports an average realized edge near the `0.15`
   half-spread the desk quoted. Buying below fair value and selling above it earns the spread
   whichever way the underlying goes.

   ![The MATCHED preset, with the realized curve tracking the truth curve](docs/ui-matched.jpg)

2. Click **STEAMROLLER**. Reality is now Merton jump-diffusion and the desk still prices
   Black-Scholes, so every quote is wrong by about `-4.06` per contract, roughly twenty-seven
   times the half-spread. The realized curve gets violent. Now read the verdict. It says
   **MISPRICED · FLOW BALANCED**, and the average edge is still positive. That is not a bug,
   and the next step explains it.

3. Set **Flow skew** to `1` and let the run finish. Same world, same wrong model, same spread.
   The verdict flips to **STEAMROLLER** and the realized curve falls off a cliff.

Nothing changed between runs 2 and 3 except which side of the market the clients take.

## Why flow skew decides the answer

A level mispricing `D` adds `+D` to the gap on every contract the desk sells and `-D` on every
contract it buys. With balanced flow those cancel. The desk loses on what it sold too cheap and
gains exactly as much on what it bought too cheap, so a badly wrong model produces no
systematic loss at all. The damage is present, but it is present entirely as variance.

Real flow is not balanced. Customers are structurally net buyers of optionality and dealers are
structurally short it, which puts the desk on the side a mispricing punishes. Over 40 seeds:

| Desk | `flow_skew` | Realized edge / contract | Mean max drawdown |
|---|---:|---:|---:|
| Matched · BS / GBM | 0.0 | +0.147 ± 0.004 | 3 |
| Matched · BS / GBM | 1.0 | +0.155 ± 0.004 | 4 |
| Steamroller · BS / Merton | 0.0 | +0.137 ± 0.073 | 95 |
| Steamroller · BS / Merton | 0.5 | -1.291 ± 0.121 | 345 |
| Steamroller · BS / Merton | 1.0 | -2.622 ± 0.202 | 649 |
| Right model · Merton / Merton | 1.0 | +0.084 ± 0.064 | 92 |

Regenerate the table with `uv run python scripts/flow_skew_study.py`. It takes about four
seconds.

Read the last two rows together. Same jumpy world, same fully one-sided flow. The wrong model
loses seventeen times the half-spread per contract. The right model still banks it.

The two matched rows confirm the mechanism from the other direction: when there is no
mispricing to be exposed to, flow skew changes nothing.

## Reading the three P/L curves

The lower chart draws three cumulative curves, and every conclusion the app supports comes from
the gaps between them.

`realized` is the actual cash. It is the equity curve, and it is the only stochastic one.

`edge · model` is what the desk believes it earned: exactly the half-spread on every fill, by
construction. A desk with no independent measure of fair value sees only this line.

`edge · truth` is the genuine expected edge, measured against the true fair value rather than
the desk's own.

So `edge · model` minus `edge · truth` is systematic mispricing, and `realized` minus
`edge · truth` is hedging and jump noise. In the screenshot above, the first gap is the
`+786.19` reported as cumulative edge gap in the run summary.

## The distributions tab

The **DISTRIBUTIONS** tab answers the question behind the P/L curves: how different are these
worlds, really? It draws terminal-return histograms for GBM, Merton, and the chosen security on
shared bins, with mean, standard deviation, skew, excess kurtosis, worst, best, and 1% VaR
underneath.

![Terminal return distributions for GBM and Merton on shared bins](docs/ui-distributions.jpg)

The two distributions above have nearly the same mean, `+1.41%` for GBM against `+1.29%` for
Merton. The tails are not close. Merton's 1% VaR is `-52.6%` against GBM's `-19.7%`, and its
worst path is `-79.8%` against `-35.1%`. A desk that prices the first and lives in the second
is not getting the middle of the distribution wrong. It is getting the tail wrong, and
one-sided flow is what makes it pay for that.

The server ships bin counts rather than raw samples, so a 15,000-path request is a small
response. Draws are not paired across models, so each histogram carries its own Monte Carlo
error.

## Running against real securities

Beyond GBM and Merton, the true process can be the actual behaviour of a real security, either
replayed verbatim or block-bootstrapped so that seeds produce different runs. Ten securities
ship with the app, chosen so that model risk varies sharply across them rather than for
liquidity:

| Ticker | Annualized vol | Daily excess kurtosis | Why it is here |
|---|---:|---:|---|
| `SPY` | 19.3% | 14.2 | Index benchmark, strong negative skew |
| `QQQ` | 22.0% | 7.3 | Tech beta, same structural shape |
| `IWM` | 24.5% | 6.8 | Small caps, different skew profile |
| `AAPL` | 31.7% | 6.5 | Earnings jumps plus a real dividend |
| `NVDA` | 48.9% | 8.8 | The steamroller in real data |
| `TSLA` | 57.2% | 4.7 | Fat tails, retail-driven flow |
| `META` | 39.9% | 20.7 | The 26% single-day drop, 3 Feb 2022 |
| `GME` | 81.1% | 70.0 | The January 2021 squeeze |
| `GLD` | 18.5% | 6.6 | Non-equity, calmer tails |
| `TLT` | 14.8% | 3.3 | Rates, and a 4.8% dividend yield that exercises the carry term |

Daily data runs from 4 January 2006 to 14 August 2026, except `TSLA` (from June 2010) and
`META` (from May 2012). The numbers above come from `data/securities.json`, which
`scripts/build_history.py` writes.

Empirical mode has no closed-form fair value, so the truth against which the desk is scored is
itself a Monte Carlo estimate on a grid. That estimation error is real and the UI reports it as
`truth grid stderr`. Read `edge · truth` together with its band, not as an exact number.

## What you can change

The left rail exposes every field of `SimConfig` in `api/schemas.py`, and the field names are
also the DOM element ids. The groups are:

- **Contract.** Spot, strike, maturity, call or put. Maturity is constant: the desk quotes a
  fresh contract at the same time to expiry every tick rather than aging one toward expiry.
- **True dynamics.** GBM, Merton, historical replay, or historical bootstrap, plus the
  parameters each one needs.
- **Pricing, the market maker's belief.** Pricing model, rate, dividend yield, and the vol the
  desk prices with. Leave the vol blank and the desk gets the true one.
- **Market making.** Half-spread, quote size, fill intensity, flow skew.
- **Simulation.** Hedge steps per contract life, quoting ticks, horizon, seed, replay speed.

Every field carries its own validation constraint, so a bad value returns a 422 naming the
field rather than being silently clamped. `extra="forbid"` is set deliberately: a typo in a
front-end field name becomes a loud error instead of a default.

## Repository layout

```
api/         FastAPI routes and Pydantic schemas. No mathematics.
engine/      pricing, paths, hedging, empirical, simulator
static/      index.html, app.js, style.css, vendored typeface
data/        committed returns fixture, 49,115 rows, 556 KB
scripts/     build_history.py and flow_skew_study.py, both dev-only
frontend/    the designer's source file, kept for reference
tests/       441 tests
docs/        screenshots used by this file
```

The engine dependency graph runs one way only. `simulator.py` imports `paths.py`,
`pricing.py`, `hedging.py`, and `empirical.py`; `hedging.py` imports `pricing.py`; nothing
imports back up. `empirical.py` is the only module that touches the filesystem, `pricing.py`
knows nothing about simulation, and `simulator.py` knows nothing about HTTP. That is why the
pricing tests can check put-call parity across a moneyness grid without constructing a
request, and why swapping the desk's model for the true one is a single argument rather than a
branch through the engine.

## HTTP API

| Method | Path | Returns |
|---|---|---|
| `GET` | `/api/health` | Status and whether the fixture loaded |
| `GET` | `/api/defaults` | Starting values for every control |
| `GET` | `/api/securities` | Bundled tickers with date ranges and moments |
| `POST` | `/api/simulate` | One simulation and its full time series |
| `POST` | `/api/distributions` | Terminal-return distributions for GBM, Merton, and the chosen security |
| `GET` | `/docs` | Interactive OpenAPI documentation |

A simulation returns the whole series in one response and the browser replays it client-side,
so scrubbing the chart costs nothing and changing the replay speed does not re-run anything. A
synthetic run takes about 20 ms, an empirical one about 65 ms, and a 15,000-path distribution
request about 155 ms.

```bash
curl -s -X POST http://127.0.0.1:5001/api/simulate \
  -H 'content-type: application/json' \
  -d '{"path_model":"merton","pricing_model":"black_scholes","lam":4,"flow_skew":1,"seed":0}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["summary"])'
```

## Tests

```bash
uv sync --group dev
uv run pytest
```

441 tests, about 90 seconds. They cover put-call parity across a moneyness and maturity grid
for both pricing models, Merton collapsing to Black-Scholes when the jump intensity is zero,
greeks against finite differences, deep out-of-the-money precision in the far tail, the drift
compensator, bootstrap block-length behaviour, and a 40-seed expectancy check that a matched
desk earns close to the half-spread it quotes. That last one is the acceptance test for the
whole engine: a mean systematically far from the quoted spread means something upstream is
wrong.

## Regenerating the price history

You only need this to extend the window or add a ticker. `yfinance` and `pandas` are used here
and nowhere else, and the running application never touches the network.

```bash
uv sync --group fixture
uv run python scripts/build_history.py
```

The script fetches with `auto_adjust=False` and uses `Close`, on purpose. `Adj Close` is a
total-return series, so building returns from it and also setting a dividend yield `q` counts
the dividend twice. The simulated path then drifts low against the pricer's forward and every
quote is subtly wrong in a way that looks like model risk but is a data bug.

## Limits

Fills are simplified: each side fills with an independent probability every tick, scaled by
flow skew. The desk quotes one strike and one maturity. Hedging is discrete and there are no
transaction costs. Convertible bonds are specified in `architecture.md` §13, including the
Tsiveriotis-Fernandes solver and the path-dependent soft call, but they are not built.

This is an educational simulator, not trading or investment advice.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
