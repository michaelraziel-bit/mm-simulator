"""Regenerate the flow-skew table in README.md and architecture.md §6.2.

    uv run python scripts/flow_skew_study.py

Runs six desk configurations over the same 40 seeds and prints a Markdown table
of the mean realized edge per contract, its standard error, and the mean maximum
drawdown. Takes about 4 seconds. No network, no extra dependencies.

The result the table exists to show: a mispriced desk looks healthy at
`flow_skew = 0`. A level mispricing D adds +D to the gap on every contract sold
and -D on every contract bought, so balanced flow cancels it. Raise `flow_skew`
and the loss appears. See architecture.md §6.2.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# The project is not an installed package (`tool.uv.package = false`), so the
# repository root has to be on the path before the engine imports resolve.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.schemas import SimConfig  # noqa: E402
from engine.simulator import run_simulation  # noqa: E402

SEEDS = 40
FILL_INTENSITY = 0.5

# The STEAMROLLER preset's jump parameters, from static/app.js.
JUMPS = {"lam": 4.0, "jump_mean": -0.12, "jump_std": 0.18}

BS_GBM = {"pricing_model": "black_scholes", "path_model": "gbm"}
BS_MERTON = {"pricing_model": "black_scholes", "path_model": "merton", **JUMPS}
MERTON_MERTON = {"pricing_model": "merton", "path_model": "merton", **JUMPS}

CASES: list[tuple[str, dict, float]] = [
    ("Matched · BS / GBM", BS_GBM, 0.0),
    ("Matched · BS / GBM", BS_GBM, 1.0),
    ("Steamroller · BS / Merton", BS_MERTON, 0.0),
    ("Steamroller · BS / Merton", BS_MERTON, 0.5),
    ("Steamroller · BS / Merton", BS_MERTON, 1.0),
    ("Right model · Merton / Merton", MERTON_MERTON, 1.0),
]


def main() -> int:
    print("| Desk | `flow_skew` | Realized edge / contract | Mean max drawdown |")
    print("|---|---:|---:|---:|")

    for label, overrides, skew in CASES:
        edges = np.empty(SEEDS)
        drawdowns = np.empty(SEEDS)
        for seed in range(SEEDS):
            cfg = SimConfig(
                fill_intensity=FILL_INTENSITY, flow_skew=skew, seed=seed, **overrides
            )
            summary = run_simulation(cfg, None)[0]["summary"]
            edges[seed] = summary["avg_realized_edge"]
            drawdowns[seed] = summary["max_drawdown"]

        stderr = edges.std(ddof=1) / np.sqrt(SEEDS)
        print(
            f"| {label} | {skew:.1f} | "
            f"{edges.mean():+.3f} ± {stderr:.3f} | {drawdowns.mean():.0f} |"
        )

    print(
        f"\n{SEEDS} seeds, `fill_intensity = {FILL_INTENSITY}`, "
        "all other fields at their defaults."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
