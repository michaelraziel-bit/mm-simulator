"""FastAPI application. Contains no mathematics.

Run:
    uv run uvicorn api.app:app --reload --port 5001
    # UI   http://127.0.0.1:5001
    # docs http://127.0.0.1:5001/docs
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import DistributionRequest, SimConfig
from engine.empirical import Fixture, FixtureError
from engine.simulator import run_simulation, simulate_return_distributions

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"

app = FastAPI(
    title="Market Making Simulator",
    version="2.0.0",
    description=(
        "Options market making under model risk. The desk quotes a rolling "
        "constant-maturity contract and realizes every fill on the spot; you choose "
        "the model it prices with and, separately, the process that actually drives "
        "the underlying -- GBM, Merton jumps, or the real historical dynamics of a "
        "bundled security."
    ),
)

# Loaded ONCE at import. A parquet read per request would dominate the runtime of
# a fast run.
_fixture: Fixture | None = None
try:
    _fixture = Fixture.load()
except FixtureError:
    # The app still serves synthetic modes without the bundled history. Empirical
    # requests get a clear 503 telling the operator how to generate it.
    _fixture = None


def _require_fixture() -> Fixture:
    if _fixture is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "The bundled history fixture is missing. Generate it once with: "
                "uv sync --group fixture && uv run python scripts/build_history.py"
            ),
        )
    return _fixture


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


@app.get("/api/defaults", tags=["config"])
def defaults() -> dict:
    """Starting values for the control panel. Replaces the Jinja injection."""
    return SimConfig().model_dump()


@app.get("/api/securities", tags=["config"])
def securities() -> dict:
    """Bundled tickers with date ranges, realized vol, skew, kurtosis, div yield."""
    if _fixture is None:
        return {}
    return _fixture.describe()


# NOTE: `def`, NOT `async def`.
#
# FastAPI dispatches on the handler signature: a sync handler runs in a
# threadpool, an async handler runs ON the event loop. A simulation is seconds of
# CPU-bound NumPy with no await in it, so `async def` here would block every other
# request -- static files and health checks included -- and the app would appear
# hung under a second concurrent user. See architecture.md §9.2.
@app.post("/api/simulate", tags=["run"])
def simulate(cfg: SimConfig) -> dict:
    """Run one simulation and return the full time series."""
    fixture = _require_fixture() if cfg.is_empirical else _fixture
    t0 = time.perf_counter()
    try:
        result, meta = run_simulation(cfg, fixture)
    except FixtureError as exc:
        # Cross-field conditions Pydantic cannot express: an unknown ticker, or a
        # replay window that runs past the end of a series. Both depend on
        # fixture contents the schema cannot see.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    meta["runtime_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    # Echo the VALIDATED config: the client must be able to see what actually ran,
    # including values a validator overwrote (notably `horizon` in empirical modes).
    return {"config": cfg.model_dump(), "result": result, "meta": meta}


@app.post("/api/distributions", tags=["run"])
def distributions(req: DistributionRequest) -> dict:
    """Terminal-return distributions for GBM, Merton and the chosen security."""
    cfg = req.config
    t0 = time.perf_counter()
    try:
        payload = simulate_return_distributions(cfg, _fixture, n_paths=req.n_paths)
    except FixtureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return {
        "config": cfg.model_dump(),
        "result": payload,
        "meta": {"runtime_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }


@app.get("/api/health", tags=["config"])
def health() -> dict:
    return {
        "status": "ok",
        "fixture": "loaded" if _fixture is not None else "missing",
        "securities": len(_fixture.tickers) if _fixture else 0,
    }


# ---------------------------------------------------------------------------
# Static UI -- mounted LAST, because a mount shadows routes declared after it
# ---------------------------------------------------------------------------


class RevalidatingStaticFiles(StaticFiles):
    """Serve static assets with `Cache-Control: no-cache`.

    Without an explicit Cache-Control, browsers apply HEURISTIC caching to JS and
    CSS and will happily reuse a stale copy after you edit the file -- with no
    request, so the server never sees it and nothing in the logs hints at the
    problem. You then debug code the browser is not running.

    `no-cache` does not disable caching; it forces revalidation, so 304s still
    make repeat loads cheap while an edited file is always picked up.
    """

    async def get_response(self, path: str, scope):  # type: ignore[override]
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(
        STATIC / "index.html", headers={"Cache-Control": "no-cache, must-revalidate"}
    )


# Mounted LAST: a mount shadows every route declared after it.
if STATIC.is_dir():
    app.mount("/static", RevalidatingStaticFiles(directory=STATIC), name="static")
