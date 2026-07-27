"""Experiment drivers. Each returns a tidy :class:`pandas.DataFrame` and is the
only place where the sweep grids in ``configs/*.yaml`` are interpreted.

Four studies, matching the questions a VQA designer actually asks:

1. ``expressibility``  How fast does the ansatz cover state space as depth grows,
   and how far is it from a 2-design? (Sim et al. 2019; Holmes et al. 2022)
2. ``gradients``       How does the gradient variance scale with width and depth,
   and does a local cost rescue it? (McClean et al. 2018; Cerezo et al. 2021)
3. ``noise``           How much depth survives a noisy device? (Wang et al. 2021)
4. ``landscape``       What does the flattening look like on a raw cost slice?

``shot_ceiling`` and ``shots_required`` then turn the fitted exponents into widths
and shot counts, which is the form a design decision actually needs.

The per-configuration seed is derived from the configuration itself, so any
single row can be reproduced without re-running the whole sweep.
"""

from __future__ import annotations

import itertools
from zlib import crc32

import numpy as np
import pandas as pd

from . import circuits, measures
from .ansatze import get

__all__ = ["expressibility", "gradients", "noise", "noise_decay", "landscape", "tradeoff",
           "predictor", "shot_ceiling", "shots_required", "flat_mask", "decay_table", "NULL_VAR"]

NULL_VAR = 1e-24  # below this a parameter is flat to machine precision, not merely small


def _rng(seed: int, *tag) -> np.random.Generator:
    """Deterministic per-configuration generator, stable across partial reruns."""
    return np.random.default_rng(seed + crc32("|".join(map(str, tag)).encode()) % 2**31)


def _grid(cfg: dict, keys=("n_qubits", "depths")):
    return itertools.product(*(cfg[k] for k in keys))


def expressibility(cfg: dict) -> dict[str, pd.DataFrame]:
    """Fidelity-distribution descriptors over the (ansatz, width, depth) grid.

    Returns the per-configuration summary plus the transformed fidelity
    histograms the spectrum figure is drawn from, so the plots never need to
    re-simulate anything.
    """
    ec, seed = cfg["expressibility"], cfg["seed"]
    keys = list(cfg["ansatze"]) + (["haar"] if ec["include_haar_control"] else [])
    combos = sorted(set(_grid(ec)) | set(_grid(ec["width_scan"])))
    edges = np.linspace(0.0, 1.0, measures.PIT_BINS + 1)
    rows, hists = [], []
    for key, (n, L) in itertools.product(keys, combos):
        ansatz, dim = get(key), 2**n
        states = circuits.sample_states(ansatz, n, L, ec["samples"], _rng(seed, key, n, L))
        fid = measures.fidelities(states)
        lo, hi = measures.bootstrap_ci(
            fid, lambda s: measures.expressibility_kl(s, dim), ec["bootstrap"], seed=seed)
        rows.append(dict(
            ansatz=key, n_qubits=n, depth=L, n_params=ansatz.n_params(n, L),
            kl=measures.expressibility_kl(fid, dim), kl_lo=lo, kl_hi=hi,
            kl_pit=measures.expressibility_kl_pit(fid, dim),
            frame_potential_2=measures.frame_potential(fid, 2),
            eps_2design=measures.epsilon_2design(fid, dim),
            mw_entanglement=measures.meyer_wallach(states, n),
            n_fidelities=len(fid)))
        density = np.histogram(measures.pit(fid, dim), bins=edges)[0] / len(fid) * measures.PIT_BINS
        hists.append(pd.DataFrame(dict(ansatz=key, n_qubits=n, depth=L,
                                       u_left=edges[:-1], density=density)))
    return {"expressibility": pd.DataFrame(rows),
            "fidelity_histograms": pd.concat(hists, ignore_index=True)}


def gradients(cfg: dict) -> pd.DataFrame:
    """Gradient statistics over the (ansatz, width, depth, cost locality) grid.

    Two artefacts make the usual protocol of McClean et al. 2018 -- the variance
    of one hand-picked parameter, kept here as ``var_first`` -- fragile:

    * Structural zeros. An RZ that commutes with a Pauli-Z cost, or the leading
      RZ of a Rot gate acting on |0>, has an exactly vanishing derivative at
      every point. ``frac_null`` counts how much of the parameter budget is inert
      this way.
    * Dilution. Averaging over all parameters mixes gradient concentration with
      the trivial 1/n shrinkage of a cost that only touches a few qubits.

    The headline statistic is therefore ``var_max``, the variance along the
    steepest available parameter direction: if even the best direction decays
    exponentially in n, the landscape is a barren plateau in the strict sense.
    ``var_mean`` and ``var_live`` (the mean restricted to non-inert parameters)
    are kept alongside it as robustness checks.
    """
    gc, seed = cfg["gradients"], cfg["seed"]
    rows = []
    for key, (n, L), loc in itertools.product(cfg["ansatze"], _grid(gc), gc["localities"]):
        ansatz = get(key)
        if ansatz.n_params(n, L) == 0:
            continue
        g = circuits.sample_gradients(
            ansatz, n, L, loc, gc["samples"], _rng(seed, key, n, L, loc), gc["chunk"])
        var = g.var(axis=0)
        live = var > NULL_VAR
        rows.append(dict(
            ansatz=key, n_qubits=n, depth=L, locality=loc, n_params=g.shape[1],
            var_mean=float(var.mean()), var_first=float(var[0]),
            var_live=float(var[live].mean()) if live.any() else 0.0,
            var_max=float(var.max()), frac_null=float(1.0 - live.mean()),
            grad_abs_mean=float(np.abs(g).mean())))
    return pd.DataFrame(rows)


def _fit_decay(df: pd.DataFrame, column: str, min_qubits: int = 4) -> pd.DataFrame:
    """Exponential decay rate ``b`` in ``Var ~ 2**(-b n)`` for each (ansatz, depth).

    Restricted to ``n >= min_qubits`` so the fit reflects the asymptotic regime
    rather than small-system boundary effects.
    """
    out = []
    for (key, L, loc), g in df[df.n_qubits >= min_qubits].groupby(["ansatz", "depth", "locality"]):
        x, y = g["n_qubits"].to_numpy(), g[column].to_numpy()
        b, c = measures.decay_rate(x, y)
        ok = y > 0
        resid = np.log2(y[ok]) - (c - b * x[ok]) if ok.sum() > 1 else np.array([0.0])
        var_y = np.var(np.log2(y[ok])) if ok.sum() > 1 else 0.0
        out.append(dict(ansatz=key, depth=L, locality=loc, decay_rate=b,
                        log2_intercept=c, n_points=int(ok.sum()),
                        r2=float(1 - np.var(resid) / var_y) if var_y > 0 else float("nan")))
    return pd.DataFrame(out)


def tradeoff(expr: pd.DataFrame, grad: pd.DataFrame, n_qubits: int = 4) -> pd.DataFrame:
    """Join the two studies at a common width to expose the expressibility-
    trainability relation predicted by Holmes et al. 2022."""
    df = expr.merge(grad, on=["ansatz", "n_qubits", "depth"], suffixes=("", "_g"))
    return df[df.n_qubits == n_qubits].reset_index(drop=True)


def predictor(expr: pd.DataFrame, decay: pd.DataFrame, n_qubits: int = 4,
              min_points: int = 4) -> pd.DataFrame:
    """Pair each fitted decay exponent with descriptors measured on a small circuit.

    The practical question behind the whole profiler is whether a cheap
    four-qubit simulation forecasts how trainability will degrade at widths one
    cannot simulate. Joining the exponent ``b`` to the descriptors at
    ``n_qubits`` is the direct test of that.
    """
    e = expr[expr.n_qubits == n_qubits].drop(columns=["n_qubits"])
    return decay[decay.n_points >= min_points].merge(e, on=["ansatz", "depth"])


def landscape(cfg: dict) -> pd.DataFrame:
    """Cost values on a 2D parameter slice, for visualising landscape flattening."""
    lc, seed = cfg["landscape"], cfg["seed"]
    L, res = lc["depth"], lc["resolution"]
    ansatz = get(lc["ansatz"])
    axis = np.linspace(0.0, circuits.TWO_PI, res)
    a, b = np.meshgrid(axis, axis)
    rows = []
    for n, loc in itertools.product(lc["n_qubits"], lc["localities"]):
        p = ansatz.n_params(n, L)
        base = _rng(seed, "landscape", n, loc).uniform(0, circuits.TWO_PI, p)
        theta = np.tile(base, (res * res, 1))
        theta[:, 0], theta[:, p // 2] = a.ravel(), b.ravel()
        cost = np.asarray(circuits.cost_fn(ansatz, n, L, loc)(theta))
        rows.append(pd.DataFrame(dict(n_qubits=n, depth=L, locality=loc, theta_a=a.ravel(),
                                      theta_b=b.ravel(), cost=cost)))
    return pd.concat(rows, ignore_index=True)


def noise(cfg: dict) -> pd.DataFrame:
    """Gradient variance and state purity against depth under depolarising noise.

    The noiseless studies say "go deeper to become expressive". Wang et al. 2021
    show that hardware noise says the opposite: with a depolarising channel of
    strength p after every gate, gradients decay exponentially in the number of
    gates, so depth is the axis that hurts. Sweeping both together is what turns
    the profiler into a usable depth budget rather than a one-sided argument.
    """
    nc, seed = cfg["noise"], cfg["seed"]
    grids = [(nc["ansatze"], nc["n_qubits"], nc["depths"], nc["rates"])]
    if (wc := nc.get("width_check")):
        grids.append(([wc["ansatz"]], [wc["n_qubits"]], wc["depths"], [wc["rate"]]))
    rows = []
    for keys, widths, depths, rates in grids:
        for key, n, L, p in itertools.product(keys, widths, depths, rates):
            ansatz = get(key)
            purity = circuits.sample_purity(ansatz, n, L, nc["purity_samples"],
                                            _rng(seed, "purity", key, n, L, p), p)
            for loc in nc["localities"]:
                g = circuits.sample_gradients(ansatz, n, L, loc, nc["samples"],
                                              _rng(seed, key, n, L, loc), noise=p)
                var = g.var(axis=0)
                rows.append(dict(ansatz=key, n_qubits=n, depth=L, noise=p, locality=loc,
                                 n_params=g.shape[1], var_max=float(var.max()),
                                 var_mean=float(var.mean()), purity=purity))
    return pd.DataFrame(rows)


def noise_decay(noise: pd.DataFrame, floor: float = 1e-3, locality: str = "local") -> pd.DataFrame:
    """Per-layer decay slope and usable depth for each (ansatz, noise rate).

    A noise-induced plateau is exponential in the gate count, so the natural
    exponent is a slope per *layer* rather than per qubit. ``max_depth`` is the
    deepest circuit whose steepest gradient still clears ``floor``.
    """
    d = noise[(noise.locality == locality) & (noise.n_qubits == noise.n_qubits.min())]
    out = []
    for (key, p), g in d.groupby(["ansatz", "noise"]):
        g = g.sort_values("depth")
        ok = g[g.var_max >= floor].depth
        slope = np.polyfit(g.depth, np.log2(g.var_max), 1)[0] if (g.var_max > 0).all() else np.nan
        out.append(dict(ansatz=key, noise=p, slope_per_layer=slope,
                        params_per_layer=g.n_params.iloc[-1] // g.depth.iloc[-1],
                        max_depth=int(ok.max()) if len(ok) else 0))
    return pd.DataFrame(out)


def shot_ceiling(decay: pd.DataFrame, budgets=(10**6, 10**9, 10**12),
                 min_r2: float = 0.9) -> pd.DataFrame:
    """Width at which a gradient drops below the shot-noise floor of a given budget.

    Estimating an expectation value from ``N`` shots resolves it to about
    ``1/sqrt(N)``, so a gradient component of typical size ``sqrt(Var)`` is lost
    in the noise once ``Var < 1/N``. Setting ``log2(Var) = c - b n = -log2(N)``
    gives the width ``n* = (c + log2 N) / b``.

    This extrapolates a fit made over 4 to 10 qubits and assumes the exponential
    continues, that the whole budget goes to one gradient component, and that the
    device is noiseless. It is a scale, not a guarantee.
    """
    d = decay[(decay.decay_rate > 0) & (decay.r2 >= min_r2)]
    rows = [dict(r._asdict(), shots=N, max_width=(r.log2_intercept + np.log2(N)) / r.decay_rate)
            for r in d.itertuples(index=False) for N in budgets]
    return pd.DataFrame(rows)[
        ["ansatz", "depth", "locality", "decay_rate", "log2_intercept", "r2", "shots", "max_width"]]


def shots_required(decay: pd.DataFrame, widths=(50, 100), min_r2: float = 0.9) -> pd.DataFrame:
    """Shots needed to resolve one gradient component at a target width."""
    d = decay[(decay.decay_rate > 0) & (decay.r2 >= min_r2)]
    return pd.DataFrame([
        dict(ansatz=r.ansatz, depth=r.depth, locality=r.locality, n_qubits=n,
             log10_shots=(r.decay_rate * n - r.log2_intercept) * np.log10(2))
        for r in d.itertuples(index=False) for n in widths])


def flat_mask(grad: pd.DataFrame) -> pd.Series:
    """Rows whose cost is constant by symmetry rather than concentrated.

    Sim-9 prepares a Clifford graph state before every RX layer, so no pure-Z
    correlator on two neighbouring qubits is ever reachable and the 2-local cost
    is identically zero. That is a flat landscape, but not a barren plateau, and
    it is excluded from log-scale plots and decay fits.
    """
    return grad["var_max"] <= NULL_VAR


def decay_table(grad: pd.DataFrame, column: str = "var_max") -> pd.DataFrame:
    """Public wrapper used by the reporting scripts."""
    return _fit_decay(grad[~flat_mask(grad)], column)
