"""Reproduce everything: sweeps, figures, summary.

    python scripts/run_all.py            # reuse any CSV already present
    python scripts/run_all.py --force    # recompute from scratch (about 32 minutes,
                                         # most of it the density-matrix noise sweep)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    common = ["--config", args.config] if args.config else []
    for script, extra in (("run_experiments.py", ["--force"] if args.force else []),
                          ("make_figures.py", []), ("make_report.py", [])):
        print(f"\n=== {script} ===")
        subprocess.run([sys.executable, str(HERE / script), *common, *extra], check=True)


if __name__ == "__main__":
    main()
