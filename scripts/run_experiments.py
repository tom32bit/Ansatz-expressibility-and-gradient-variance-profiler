"""Run the profiling sweeps and write tidy CSVs to ``results/data/``.

    python scripts/run_experiments.py                 # all studies, cached
    python scripts/run_experiments.py --only gradients --force
"""

from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401  (path setup)
from ansatz_profiler import config, studies

STUDIES = {
    "expressibility": studies.expressibility,
    "gradients": studies.gradients,
    "noise": studies.noise,
    "landscape": studies.landscape,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", nargs="*", choices=list(STUDIES), default=list(STUDIES))
    ap.add_argument("--force", action="store_true", help="recompute even if the CSV exists")
    args = ap.parse_args()

    cfg = config.load(args.config)
    for name in args.only:
        path = config.DATA / f"{name}.csv"
        if path.exists() and not args.force:
            print(f"[skip] {path.name} already present (use --force to recompute)")
            continue
        t0 = time.time()
        out = STUDIES[name](cfg)
        for key, df in (out if isinstance(out, dict) else {name: out}).items():
            df.to_csv(config.DATA / f"{key}.csv", index=False)
            print(f"[done] {key}.csv: {len(df)} rows in {time.time() - t0:.1f}s")

    if (config.DATA / "gradients.csv").exists():
        import pandas as pd

        decay = studies.decay_table(pd.read_csv(config.DATA / "gradients.csv"))
        for name, df in (("decay_rates", decay),
                         ("shot_ceiling", studies.shot_ceiling(decay))):
            df.to_csv(config.DATA / f"{name}.csv", index=False)
            print(f"[done] {name}.csv: {len(df)} rows")


if __name__ == "__main__":
    main()
