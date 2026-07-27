"""Render every figure from the CSVs in ``results/data/``.

    python scripts/make_figures.py
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401  (path setup)
from ansatz_profiler import config, figures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    figures.build_all(config.load(ap.parse_args().config))


if __name__ == "__main__":
    main()
