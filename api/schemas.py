"""Pydantic v2 request models.

Constraints live ON the field. That replaces the upstream original's ~50 lines of
hand-rolled try/except coercion plus post-hoc clamping, and buys three things for
free: a structured 422 naming the offending field, coercion of the strings the
browser posts, and an OpenAPI schema at /docs.

`extra="forbid"` is deliberate -- a typo in a front-end field name becomes a loud
422 rather than a silently-defaulted value.
"""

from __future__ import annotations

from typing import Literal

from typing import Any

from pydantic import BaseModel, Field, model_validator

PathModel = Literal["gbm", "merton", "historical_replay", "historical_bootstrap"]
PricingModelName = Literal["black_scholes", "merton"]
OptionType = Literal["call", "put"]
VolMode = Literal["actual", "rescale"]

TRADING_DAYS = 252


class SimConfig(BaseModel):
    """Every knob the UI exposes. Field names double as DOM element ids (§11.2)."""

    model_config = {"extra": "forbid"}

    # --- Contract ---------------------------------------------------------
    S0: float = Field(100.0, gt=0, le=1e6, description="Initial underlying price")
    K: float = Field(100.0, gt=0, le=1e6, description="Strike, fixed for every rolling contract")
    T: float = Field(
        0.25, ge=1e-3, le=5.0, description="CONSTANT time to maturity quoted every tick"
    )
    option_type: OptionType = "call"

    # --- True dynamics ----------------------------------------------------
    path_model: PathModel = "gbm"
    mu: float = Field(0.05, ge=-1.0, le=1.0, description="Real-world drift, annual")
    sigma: float = Field(0.20, gt=0, le=3.0, description="True diffusive volatility, annual")
    lam: float = Field(1.0, ge=0, le=50.0, description="Merton jump intensity, jumps/year")
    jump_mean: float = Field(-0.05, ge=-1.0, le=1.0, description="Mean log jump size")
    jump_std: float = Field(0.10, ge=0, le=1.0, description="Std of log jump size")

    # --- Empirical mode ---------------------------------------------------
    security: str | None = Field(None, description="Ticker; required in historical modes")
    start_date: str | None = Field(None, description="ISO date; historical_replay only")
    block_len: float = Field(
        20.0, ge=1.0, le=250.0,
        description="Mean bootstrap block in trading days. 1.0 = IID (destroys clustering)",
    )
    vol_mode: VolMode = Field(
        "actual", description="'actual' uses the security's real vol; 'rescale' matches sigma"
    )

    # --- Pricing ----------------------------------------------------------
    pricing_model: PricingModelName = "black_scholes"
    r: float = Field(0.02, ge=-0.05, le=0.25, description="Risk-free rate")
    q: float = Field(0.0, ge=0.0, le=0.25, description="Continuous dividend yield")
    pricing_sigma: float | None = Field(
        None, gt=0, le=3.0, description="Vol the MM prices with; blank = the true sigma"
    )

    # --- Market making ----------------------------------------------------
    half_spread: float = Field(0.15, ge=0, le=50.0, description="Half the quoted spread, in $")
    quote_size: float = Field(1.0, gt=0, le=100.0, description="Contracts per side per tick")
    fill_intensity: float = Field(0.35, ge=0, le=1.0, description="Per-side fill probability")
    flow_skew: float = Field(
        0.0,
        ge=-1.0,
        le=1.0,
        description=(
            "Client flow imbalance. 0 = balanced; +1 = clients only lift the ask "
            "(desk ends up structurally short); -1 = clients only hit the bid. "
            "Model risk is INVISIBLE at 0 -- see architecture.md §6.3."
        ),
    )

    # --- Simulation grid --------------------------------------------------
    hedge_steps: int = Field(30, ge=2, le=200, description="Rebalances over each option's life")
    n_steps: int = Field(250, ge=10, le=2000, description="Quoting ticks")
    horizon: float = Field(
        1.0, ge=1e-3, le=50.0, description="Run length in years. DERIVED in historical modes"
    )
    seed: int | None = Field(42, ge=0, le=2**32 - 1, description="Blank = nondeterministic")

    @model_validator(mode="before")
    @classmethod
    def _drop_derived_fields(cls, data: Any) -> Any:
        """Discard `horizon` in historical modes BEFORE field validation.

        Empirical data is daily, so horizon is derived from n_steps and whatever
        the client sent is irrelevant. Without this, a stale out-of-range value
        would raise a 422 about a field that has no effect -- confusing, and it
        would reject an otherwise valid request. Dropping it here means the
        field constraint never sees it and `_validate_mode` sets the real value.
        """
        if isinstance(data, dict):
            mode = data.get("path_model")
            if isinstance(mode, str) and mode.startswith("historical"):
                data = {k: v for k, v in data.items() if k != "horizon"}
        return data

    @model_validator(mode="after")
    def _validate_mode(self) -> SimConfig:
        if self.path_model in ("historical_replay", "historical_bootstrap"):
            if not self.security:
                raise ValueError(
                    f"security is required when path_model is {self.path_model!r}"
                )
            # The fixture is daily, so the grid is pinned to trading days (§5.5).
            # horizon is OVERWRITTEN, not validated -- which is why the response
            # echoes the validated config back.
            self.horizon = self.n_steps / TRADING_DAYS
        if self.path_model == "historical_replay" and not self.start_date:
            raise ValueError("start_date is required when path_model is 'historical_replay'")
        return self

    @property
    def effective_pricing_sigma(self) -> float:
        """The vol the MM actually prices with. Blank falls back to the truth."""
        return self.sigma if self.pricing_sigma is None else self.pricing_sigma

    @property
    def is_empirical(self) -> bool:
        return self.path_model in ("historical_replay", "historical_bootstrap")


class DistributionRequest(BaseModel):
    """Config plus a path count, for the distributions tab."""

    model_config = {"extra": "forbid"}

    config: SimConfig = Field(default_factory=SimConfig)
    n_paths: int = Field(15_000, ge=1_000, le=60_000)
