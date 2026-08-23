"""Numerical core of the market-making simulator.

Layering (see architecture.md §3.2) -- arrows point one way only:

    simulator.py  ->  paths.py  ->  empirical.py  ->  data/returns.parquet
          |               |
          +-------------> pricing.py

`pricing.py` knows nothing about simulation; `simulator.py` knows nothing about
HTTP; `empirical.py` is the only module that touches the filesystem.
"""
