"""Stage 7 milestone (architecture.md §15): a malformed payload must never 500."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Config endpoints
# ---------------------------------------------------------------------------


def test_defaults_round_trip_into_a_valid_config():
    r = client.get("/api/defaults")
    assert r.status_code == 200
    defaults = r.json()
    assert defaults["path_model"] == "gbm"
    assert defaults["half_spread"] == 0.15
    assert defaults["flow_skew"] == 0.0
    # The defaults the UI prefills with must themselves be accepted back.
    assert client.post("/api/simulate", json=defaults).status_code == 200


def test_securities_lists_the_bundled_universe():
    payload = client.get("/api/securities").json()
    assert {"SPY", "NVDA", "GME", "TLT"} <= set(payload)
    for rec in payload.values():
        assert rec["n_days"] > 250
        assert 0.0 < rec["ann_vol"] < 3.0
        assert "start" in rec and "end" in rec


def test_health():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["fixture"] == "loaded"
    assert body["securities"] == 10


def test_openapi_is_served():
    assert client.get("/openapi.json").status_code == 200


# ---------------------------------------------------------------------------
# Simulate
# ---------------------------------------------------------------------------


def test_empty_body_runs_the_defaults():
    r = client.post("/api/simulate", json={})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"config", "result", "meta"}
    assert len(body["result"]["S"]) == body["config"]["n_steps"] + 1
    assert body["meta"]["truth_source"] == "closed_form"
    assert body["meta"]["runtime_ms"] > 0


def test_string_values_are_coerced():
    """The browser posts strings off <input>.value; Pydantic must accept them."""
    r = client.post(
        "/api/simulate",
        json={"S0": "120", "sigma": "0.3", "n_steps": "50", "option_type": "put"},
    )
    assert r.status_code == 200
    cfg = r.json()["config"]
    assert cfg["S0"] == 120.0 and cfg["sigma"] == 0.3 and cfg["n_steps"] == 50


def test_null_means_use_the_default():
    """The UI sends null for a blank optional field."""
    r = client.post("/api/simulate", json={"pricing_sigma": None, "seed": None})
    assert r.status_code == 200
    assert r.json()["config"]["pricing_sigma"] is None


@pytest.mark.parametrize(
    "payload,field",
    [
        ({"n_steps": "abc"}, "n_steps"),
        ({"n_steps": 5}, "n_steps"),            # below ge=10
        ({"n_steps": 99999}, "n_steps"),        # above le=2000
        ({"sigma": -1.0}, "sigma"),
        ({"sigma": 0.0}, "sigma"),              # gt=0
        ({"T": -5}, "T"),
        ({"hedge_steps": 1}, "hedge_steps"),
        ({"flow_skew": 2.0}, "flow_skew"),
        ({"option_type": "straddle"}, "option_type"),
        ({"path_model": "heston"}, "path_model"),
        ({"quote_size": 0}, "quote_size"),
        ({"r": 5.0}, "r"),
    ],
)
def test_bad_values_return_422_naming_the_field(payload, field):
    """Never a 500, and the response must say WHICH field was wrong."""
    r = client.post("/api/simulate", json=payload)
    assert r.status_code == 422, r.text
    assert any(field in str(err["loc"]) for err in r.json()["detail"]), r.text


def test_unknown_field_is_rejected_not_ignored():
    """extra='forbid': a front-end typo must be loud, not silently defaulted."""
    r = client.post("/api/simulate", json={"half_sprad": 0.5})
    assert r.status_code == 422
    assert "half_sprad" in r.text


def test_empirical_without_security_is_422():
    r = client.post("/api/simulate", json={"path_model": "historical_bootstrap"})
    assert r.status_code == 422
    assert "security" in r.text


def test_replay_without_start_date_is_422():
    r = client.post(
        "/api/simulate", json={"path_model": "historical_replay", "security": "SPY"}
    )
    assert r.status_code == 422
    assert "start_date" in r.text


def test_unknown_security_is_422_with_a_helpful_message():
    """Depends on fixture contents, so it cannot be a schema constraint."""
    r = client.post(
        "/api/simulate", json={"path_model": "historical_bootstrap", "security": "WAT"}
    )
    assert r.status_code == 422
    assert "unknown security" in r.text
    assert "SPY" in r.text, "the error should list what IS available"


def test_replay_window_overrun_is_422():
    r = client.post(
        "/api/simulate",
        json={
            "path_model": "historical_replay",
            "security": "SPY",
            "start_date": "2026-08-01",
            "n_steps": 500,
        },
    )
    assert r.status_code == 422
    assert "remain in the series" in r.text


def test_replay_start_after_series_end_is_422():
    r = client.post(
        "/api/simulate",
        json={
            "path_model": "historical_replay",
            "security": "SPY",
            "start_date": "2099-01-01",
            "n_steps": 50,
        },
    )
    assert r.status_code == 422
    assert "after the last observation" in r.text


def test_horizon_is_overwritten_and_echoed_back(fixture_free=None):
    """Empirical modes DERIVE horizon; the echo is how the client learns that."""
    r = client.post(
        "/api/simulate",
        json={
            "path_model": "historical_bootstrap",
            "security": "SPY",
            "n_steps": 504,
            "horizon": 99.0,
        },
    )
    assert r.status_code == 200
    assert r.json()["config"]["horizon"] == pytest.approx(2.0, rel=1e-9)


def test_empirical_run_reports_grid_truth():
    r = client.post(
        "/api/simulate",
        json={"path_model": "historical_bootstrap", "security": "NVDA", "n_steps": 60},
    )
    assert r.status_code == 200
    meta = r.json()["meta"]
    assert meta["truth_source"] == "grid_mc"
    assert meta["truth_out_of_range_ticks"] == 0


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def test_distributions_default_body():
    r = client.post("/api/distributions", json={})
    assert r.status_code == 200
    res = r.json()["result"]
    assert set(res["models"]) == {"gbm", "merton"}
    assert len(res["edges"]) == 71
    assert len(res["models"]["gbm"]["counts"]) == 70


def test_distributions_with_a_security():
    r = client.post(
        "/api/distributions",
        json={
            "config": {"path_model": "historical_bootstrap", "security": "GME"},
            "n_paths": 3000,
        },
    )
    assert r.status_code == 200
    assert "empirical" in r.json()["result"]["models"]


@pytest.mark.parametrize("n_paths", [10, 500_000])
def test_distribution_path_count_is_bounded(n_paths):
    r = client.post("/api/distributions", json={"config": {}, "n_paths": n_paths})
    assert r.status_code == 422


def test_distributions_ship_counts_not_samples():
    r = client.post("/api/distributions", json={"config": {}, "n_paths": 50_000})
    blob = r.text
    assert "returns" not in r.json()["result"]["models"]["gbm"]
    # 50k samples x 2 models as JSON would be megabytes.
    assert len(blob) < 400_000, f"payload is {len(blob)} bytes"


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------


def test_index_is_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_static_assets_are_served():
    """The design draws its own SVG, so there is no charting library to vendor."""
    for path in (
        "/static/app.js",
        "/static/style.css",
        "/static/fonts.css",
        "/static/fonts/google-sans-code-400-latin.woff2",
    ):
        assert client.get(path).status_code == 200, path


def test_simulate_returns_a_fill_blotter():
    """The design's FILL BLOTTER panel needs per-trade records, not just totals."""
    r = client.post("/api/simulate", json={"n_steps": 80, "seed": 3})
    assert r.status_code == 200
    res = r.json()["result"]
    fills = res["fills"]
    assert fills, "a default run should trade"
    assert all(set(f) == {"i", "side", "px", "pnl"} for f in fills)
    assert all(f["side"] in ("BUY", "SELL") for f in fills)
    assert all(0 <= f["i"] < 80 for f in fills)
    assert [f["i"] for f in fills] == sorted(f["i"] for f in fills), "blotter must be chronological"

    s = res["summary"]
    assert sum(f["side"] == "BUY" for f in fills) == s["contracts_bought"]
    assert sum(f["side"] == "SELL" for f in fills) == s["contracts_sold"]
    assert sum(f["pnl"] for f in fills) == pytest.approx(s["final_realized_pnl"], rel=1e-9)


def test_summary_reports_per_contract_mispricing():
    """avg_mispricing is the LEVEL error and does not cancel under balanced flow,
    unlike the cumulative model_vs_truth_gap."""
    matched = client.post("/api/simulate", json={"path_model": "gbm", "n_steps": 60}).json()
    assert matched["result"]["summary"]["avg_mispricing"] == pytest.approx(0.0, abs=1e-12)

    mism = client.post("/api/simulate", json={
        "path_model": "merton", "pricing_model": "black_scholes",
        "lam": 4.0, "jump_mean": -0.12, "jump_std": 0.18, "n_steps": 60,
    }).json()
    # Black-Scholes underprices a jumpy world, so the level error is negative.
    assert mism["result"]["summary"]["avg_mispricing"] < -0.5
