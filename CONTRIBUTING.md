# Contributing

## Set up

```bash
uv sync --group dev
uv run pytest
uv run main.py
```

The suite is 441 tests and takes about 90 seconds. Run it before you open a pull request. CI
runs the same command on Python 3.13.

## Where code goes

`architecture.md` §3.2 fixes the dependency graph, and the arrows point one way only. What the
code imports today:

```
api/app.py  ->  engine/simulator.py  ->  engine/paths.py
                        |             ->  engine/pricing.py
                        |             ->  engine/hedging.py  ->  engine/pricing.py
                        +-------------->  engine/empirical.py  ->  data/returns.parquet
```

Keep mathematics out of `api/`, keep HTTP out of `engine/`, and let `empirical.py` be the only
module that reads the filesystem. If a change needs a new arrow, say so in the pull request
rather than adding it quietly.

## Adding a control

A new knob touches four places, in this order:

1. A field on `SimConfig` in `api/schemas.py`, with its constraint on the field.
2. An input in `static/index.html` whose `id` matches the field name exactly.
3. The `FIELDS` list in `static/app.js`.
4. A test that a bad value returns a 422 naming the field.

The schema sets `extra="forbid"`, so a mismatch between step 1 and step 2 fails loudly instead
of falling back to a default.

## Changing numbers in the docs

Any figure in `README.md` or `architecture.md` has to be reproducible from a committed command.
The flow-skew table comes from `scripts/flow_skew_study.py`, and the per-security statistics
come from `data/securities.json`, which `scripts/build_history.py` writes. If you change the
engine and a number moves, regenerate the table in the same commit.

## Pull requests

Say what changed and why. If the change moves a measured result, include the before and after
numbers and the command that produced them.
