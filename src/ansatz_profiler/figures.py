"""Figures for the profiler.

Every figure is drawn from the CSVs in ``results/data/``; nothing here re-runs a
simulation, so plots and numbers can never drift apart.

Design notes
------------
Series colour is fixed per ansatz in :mod:`ansatz_profiler.ansatze` and never
recycled, so an ansatz keeps the same hue in every panel. Ordered quantities
(depth, noise rate, shot budget) are magnitudes, so they take a single-hue
sequential ramp rather than more categorical colours.

The six-hue categorical set clears the adjacent-pair colour-vision separation
gates that line charts are held to, but not the all-pairs gates a shared scatter
would need. Figures that would otherwise overlay six point clouds therefore drop
colour as the identity channel: Figure 5 carries identity in marker shape on a
single ink, and Figure 9's bars use colour for the shot budget with text row
labels for the ansatz.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .ansatze import REGISTRY, get
from .config import DATA, FIGURES

__all__ = ["build_all"]

# palette roles -------------------------------------------------------------
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
MARKERS = ["o", "s", "^", "D", "v", "P"]

ORDER = ["product", "sim9", "sim19", "hardware_efficient", "strongly_entangling", "two_design"]
SHORT = {"product": "Product", "sim9": "Sim-9", "sim19": "Sim-19",
         "hardware_efficient": "Hardware-eff.", "strongly_entangling": "Strongly-ent.",
         "two_design": "2-design", "haar": "Haar"}


def _style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "grid.color": GRID, "grid.linewidth": 0.7, "lines.linewidth": 2.0,
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 130,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _grid(ax, axis: str = "both") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, alpha=0.9)


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {name}.png / .pdf")


def _chip_title(ax, key: str) -> None:
    """Panel title carrying the series colour as a small leading chip."""
    ax.set_title(f"  {SHORT[key]}", loc="left", pad=6)
    ax.plot([0.005], [1.038], marker="s", ms=5, color=get(key).color,
            transform=ax.transAxes, clip_on=False)


def _legend(fig, keys: Iterable[str], extra: list | None = None, **kw) -> None:
    handles = [Line2D([], [], color=get(k).color, marker=MARKERS[ORDER.index(k)],
                      ms=5, lw=2, label=REGISTRY[k].label) for k in keys]
    fig.legend(handles=handles + (extra or []), **kw)


def _stack_labels(ax, x, items: list[tuple[float, str, str]], gap: float = 0.058) -> None:
    """Right-edge direct labels, nudged apart so overlapping series stay legible."""
    lo, hi = (np.log2(v) for v in ax.get_ylim())
    prev = 2.0
    for y, text, color in sorted(items, key=lambda t: -t[0]):
        prev = min((np.log2(y) - lo) / (hi - lo), prev - gap)
        ax.annotate(text, (x, prev), xycoords=("data", "axes fraction"), xytext=(5, 0),
                    textcoords="offset points", fontsize=7, color=color,
                    fontweight="600", va="center")


# --------------------------------------------------------------------------- #
# 1. fidelity spectrum
# --------------------------------------------------------------------------- #
def fig_fidelity_spectrum(hist: pd.DataFrame, n_qubits: int = 4) -> None:
    """Where each ansatz puts probability that the Haar measure does not.

    Fidelities are pushed through their own Haar CDF, so a perfectly Haar-random
    ensemble is uniform on [0, 1]. Plotting the log-ratio of the observed density
    to that uniform reference turns expressibility into a picture: neutral means
    Haar-like, red is a surplus of state pairs at that fidelity, blue a deficit.
    The Haar control panel shows what pure sampling noise looks like.
    """
    d = hist[hist.n_qubits == n_qubits]
    keys, depths = ORDER + ["haar"], sorted(d.depth.unique())
    fig, axes = plt.subplots(2, 4, figsize=(13.4, 5.6), sharex=True, sharey=True)
    for ax, key in zip(axes.ravel(), keys):
        p = d[d.ansatz == key].pivot_table(index="depth", columns="u_left", values="density")
        z = np.log2(np.maximum(p.to_numpy(), 2**-4.0))
        im = ax.pcolormesh(np.append(p.columns, 1.0), np.arange(len(depths) + 1), z,
                           cmap=DIVERGING, vmin=-1.5, vmax=1.5)
        _chip_title(ax, key)
        ax.set_yticks(np.arange(len(depths)) + 0.5, [str(x) for x in depths], fontsize=8)
    for c in range(len(keys) - len(axes[0]), axes.shape[1]):
        axes[1, c].set_axis_off()  # trailing empty cells
        axes[0, c].tick_params(labelbottom=True)  # their x labels move up one row
    for ax in axes[1]:
        ax.set_xlabel("Haar quantile of the fidelity,  $u=F_{\\mathrm{Haar}}(F)$")
    axes[0, -1].set_xlabel("Haar quantile of the fidelity,  $u=F_{\\mathrm{Haar}}(F)$")
    for ax in axes[:, 0]:
        ax.set_ylabel("layers $L$")
    cb = fig.colorbar(im, ax=axes, fraction=0.016, pad=0.012, extend="both")
    cb.set_label("$\\log_2$ (observed density / Haar density)", color=INK2)
    cb.set_ticks([-1.5, -0.75, 0, 0.75, 1.5], labels=["$1/3$", "$0.6\\times$", "Haar",
                                                      "$1.7\\times$", "$3\\times$"])
    cb.outline.set_visible(False)
    fig.suptitle(f"Fidelity spectrum against the Haar reference  ({n_qubits} qubits)",
                 x=0.02, ha="left", fontsize=13, fontweight="600")
    fig.text(0.02, 0.925, "Neutral rows are indistinguishable from Haar. Red at the left edge is "
             "a surplus of near-orthogonal state pairs, red at the right edge a surplus of "
             "near-identical ones; a restricted ansatz shows both, with a deficit in between.",
             color=INK2, fontsize=8.5)
    _save(fig, "fig1_fidelity_spectrum")


# --------------------------------------------------------------------------- #
# 2. convergence to Haar
# --------------------------------------------------------------------------- #
def fig_haar_convergence(expr: pd.DataFrame, n_qubits: int = 4) -> None:
    """Expressibility, 2-design distance and entangling capability versus depth."""
    d = expr[expr.n_qubits == n_qubits]
    haar = d[d.ansatz == "haar"]
    panels = [("kl", "$D_{\\mathrm{KL}}(P_{\\mathrm{PQC}}\\,\\|\\,P_{\\mathrm{Haar}})$",
               "Expressibility", True),
              ("eps_2design", "$\\epsilon_2=|\\,\\mathcal{F}^{(2)}-\\mathcal{F}^{(2)}_{\\mathrm{Haar}}|$",
               "Distance to a state 2-design", True),
              ("mw_entanglement", "Meyer-Wallach $Q$", "Entangling capability", False)]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0))
    for ax, (col, ylab, title, logy) in zip(axes, panels):
        lo, hi = haar[col].min(), haar[col].max()
        ax.axhspan(lo, hi, color=MUTED, alpha=0.18, lw=0,
                   label="Haar control" if col == "kl" else None)
        ax.axhline(haar[col].median(), color=MUTED, lw=1.2, ls=(0, (4, 3)))
        for key in ORDER:
            g = d[d.ansatz == key].sort_values("depth")
            ax.plot(g.depth, g[col], color=get(key).color, marker=MARKERS[ORDER.index(key)],
                    ms=4.5, mec=SURFACE, mew=0.8)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("layers $L$")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left", pad=6)
        _grid(ax)
    axes[2].annotate("Haar value", (0.02, haar.mw_entanglement.median()),
                     xycoords=("axes fraction", "data"), xytext=(0, 4),
                     textcoords="offset points", color=MUTED, fontsize=7.5)
    axes[2].set_ylim(-0.05, 1.12)
    band = Patch(fc=MUTED, alpha=0.18, label="Haar control (finite-sample floor)")
    _legend(fig, ORDER, extra=[band], loc="lower center", ncol=7,
            bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Convergence of the ansatz ensemble towards Haar randomness  ({n_qubits} qubits)",
                 x=0.02, ha="left", fontsize=13, fontweight="600")
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    _save(fig, "fig2_haar_convergence")


# --------------------------------------------------------------------------- #
# 3. gradient variance scaling
# --------------------------------------------------------------------------- #
def fig_gradient_scaling(grad: pd.DataFrame, decay: pd.DataFrame, depths=(2, 8)) -> None:
    """Variance of the steepest parameter direction against qubit count."""
    from .studies import flat_mask

    d = grad[~flat_mask(grad)]
    fig, axes = plt.subplots(2, len(depths), figsize=(11.0, 7.4), sharex=True, sharey=True)
    for r, loc in enumerate(("global", "local")):
        for c, L in enumerate(depths):
            ax, sub = axes[r, c], d[(d.locality == loc) & (d.depth == L)]
            ref_n = np.array(sorted(sub.n_qubits.unique()), dtype=float)
            ax.plot(ref_n, 0.4 * 2.0**-ref_n, color=AXIS, lw=1.4, ls=(0, (5, 3)), zorder=1)
            labels = []
            for key in ORDER:
                g = sub[sub.ansatz == key].sort_values("n_qubits")
                if not len(g):
                    continue
                ax.plot(g.n_qubits, g.var_max, color=get(key).color,
                        marker=MARKERS[ORDER.index(key)], ms=4.5, mec=SURFACE, mew=0.8)
                fit = decay[(decay.ansatz == key) & (decay.depth == L) & (decay.locality == loc)]
                # only quote an exponent where the power law actually holds
                if len(fit) and fit.n_points.iloc[0] >= 4 and fit.r2.iloc[0] >= 0.9:
                    labels.append((g.var_max.iloc[-1], f"b={fit.decay_rate.iloc[0]:.2f}",
                                   get(key).color))
            ax.set_yscale("log", base=2)
            ax.set_xlim(1.5, 12.4)
            ax.set_title(f"{loc} cost,  L = {L}", loc="left", pad=6)
            _grid(ax)
            _stack_labels(ax, 10, labels)
            if r == 1:
                ax.set_xlabel("qubits $n$")
            if c == 0:
                ax.set_ylabel("$\\mathrm{Var}_\\theta[\\partial C]$  (steepest direction)")
    axes[0, 0].annotate("$2^{-n}$ guide", (3.0, 0.4 * 2.0**-3.0), xytext=(-2, -16),
                        textcoords="offset points", color=MUTED, fontsize=7.5, ha="center")
    _legend(fig, ORDER, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("Gradient variance versus circuit width", x=0.02, ha="left",
                 fontsize=13, fontweight="600")
    fig.text(0.02, 0.935, "b is the fitted exponent in Var $\\sim 2^{-bn}$ over n >= 4. "
             "A global cost drives every entangling ansatz to b $\\approx$ 1; a local cost "
             "spares only the genuinely shallow ones.", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    _save(fig, "fig3_gradient_scaling")


# --------------------------------------------------------------------------- #
# 4. trainability frontier
# --------------------------------------------------------------------------- #
def fig_plateau_frontier(grad: pd.DataFrame) -> None:
    """Where in the (width, depth) plane each ansatz stops being trainable."""
    from .studies import NULL_VAR

    fig, axes = plt.subplots(2, len(ORDER), figsize=(15.0, 5.8), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.12, "hspace": 0.22})
    piv = {(k, loc): grad[(grad.ansatz == k) & (grad.locality == loc)]
           .pivot_table(index="depth", columns="n_qubits", values="var_max")
           for k in ORDER for loc in ("global", "local")}
    finite = np.log2(np.concatenate([p.to_numpy().ravel() for p in piv.values()]) + 1e-40)
    vmin, vmax = np.percentile(finite[finite > -100], [1, 99])
    for r, loc in enumerate(("global", "local")):
        for c, key in enumerate(ORDER):
            ax, p = axes[r, c], piv[(key, loc)]
            rows = np.arange(len(p.index))  # equal-height rows: depth is ordinal here
            z = np.ma.masked_invalid(np.log2(np.where(p.to_numpy() > NULL_VAR, p.to_numpy(), np.nan)))
            im = ax.pcolormesh(p.columns, rows, z, cmap=SEQ.reversed(), vmin=vmin,
                               vmax=vmax, shading="nearest")
            hit = np.argwhere(z.filled(np.inf) < np.log2(1e-3))  # below the shot-noise budget
            ax.scatter(p.columns[hit[:, 1]], rows[hit[:, 0]], s=7, color=SURFACE, lw=0, zorder=4)
            ax.set_facecolor("#efeee9")  # cells left blank are flat by symmetry
            if r == 0:
                _chip_title(ax, key)
            if r == 1:
                ax.set_xlabel("qubits $n$")
            if c == 0:
                ax.set_ylabel(f"{loc} cost\nlayers $L$")
            ax.set_yticks(rows, [str(x) for x in p.index], fontsize=8)
            ax.set_xticks([2, 4, 6, 8, 10])
    cb = fig.colorbar(im, ax=axes, fraction=0.014, pad=0.012)
    cb.set_label("$\\log_2 \\mathrm{Var}_\\theta[\\partial C]$", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle("Trainability frontier across width and depth", x=0.02, ha="left",
                 fontsize=13, fontweight="600")
    fig.text(0.02, 0.925, "Darker is flatter. A dot marks Var $<10^{-3}$, roughly where a "
             "gradient needs more than $10^{6}$ shots to resolve. Grey cells are constant by "
             "symmetry rather than concentrated.", color=INK2, fontsize=8.5)
    _save(fig, "fig4_plateau_frontier")


# --------------------------------------------------------------------------- #
# 5. expressibility versus trainability
# --------------------------------------------------------------------------- #
def _pooled_panel(ax, d: pd.DataFrame, col: str, xlabel: str, title: str, logx: bool) -> None:
    """Pooled relation across every ansatz.

    Identity is carried by marker shape, not colour: the six-hue categorical set
    does not clear the all-pairs colour-vision gates a shared scatter needs, and
    the message here is the pooled trend rather than any single family.
    """
    from scipy.stats import spearmanr

    x, y = d[col].to_numpy(), d.decay_rate.to_numpy()
    rho, pval = spearmanr(x, y)
    for key, g in d.groupby("ansatz"):
        ax.scatter(g[col], g.decay_rate, s=34, color=INK2, alpha=0.72, lw=0.8,
                   marker=MARKERS[ORDER.index(key)], facecolor="none", edgecolor=INK2)
    lx = np.log10(x) if logx else x
    grid = np.linspace(lx.min(), lx.max(), 2)
    ax.plot(10**grid if logx else grid, np.polyval(np.polyfit(lx, y, 1), grid),
            color=INK2, lw=1.5, ls=(0, (5, 3)), zorder=0)
    flag = "" if pval < 0.05 else "   (not significant)"
    ax.annotate(f"Spearman $\\rho$ = {rho:+.2f},  p = {pval:.1e}{flag}", (0.03, 0.04),
                xycoords="axes fraction", fontsize=8, color=INK, fontweight="600")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", pad=6)
    ax.set_ylabel("fitted decay exponent  $b$")
    _grid(ax)


def fig_expressibility_trainability(pred: pd.DataFrame) -> None:
    """Do cheap 4-qubit descriptors forecast how trainability decays with width?

    The first two panels say yes for a local cost: an ansatz that is already
    close to a 2-design, or already maximally entangling, on four qubits is the
    one whose gradients will vanish fastest as the register grows. The third is
    the control that keeps the claim honest. Under a global cost the same
    descriptors carry no signal, because there the observable rather than the
    ansatz sets the plateau (Cerezo et al. 2021).
    """
    panels = [("local", "eps_2design", "distance to a 2-design,  $\\epsilon_2$  (4 qubits)",
               "local cost: closer to a 2-design, faster decay", True),
              ("local", "mw_entanglement", "Meyer-Wallach $Q$  (4 qubits)",
               "local cost: more entangling, faster decay", False),
              ("global", "mw_entanglement", "Meyer-Wallach $Q$  (4 qubits)",
               "control - global cost: no relation", False)]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.6), sharey=True)
    for ax, (loc, col, xlab, title, logx) in zip(axes, panels):
        _pooled_panel(ax, pred[pred.locality == loc], col, xlab, title, logx)
    axes[0].set_ylim(-0.2, 1.75)
    handles = [Line2D([], [], ls="", marker=MARKERS[i], mfc="none", mec=INK2, ms=6,
                      label=SHORT[k]) for i, k in enumerate(ORDER)]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("More expressive means flatter, and four qubits already show it",
                 x=0.02, y=1.03, ha="left", fontsize=13, fontweight="600")
    fig.text(0.02, 0.955, "Each point is one ansatz at one depth: descriptors measured at "
             "4 qubits, exponent $b$ fitted over 4 to 10 qubits. Dashed line is a least-squares "
             "trend; the quoted statistic is a rank correlation.", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    _save(fig, "fig5_expressibility_trainability")


# --------------------------------------------------------------------------- #
# 6. landscape flattening
# --------------------------------------------------------------------------- #
def fig_landscape(land: pd.DataFrame, cfg: dict) -> None:
    """Raw cost slices on a shared colour scale, with autoscaled insets."""
    lc = cfg["landscape"]
    lim = float(np.abs(land.cost).max())
    norm = TwoSlopeNorm(0.0, -lim, lim)
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.6), sharex=True, sharey=True)
    for ax, (loc, n) in zip(axes.ravel(),
                            [(l, n) for l in lc["localities"] for n in lc["n_qubits"]]):
        g = land[(land.n_qubits == n) & (land.locality == loc)]
        side = int(np.sqrt(len(g)))
        a, b, z = (g[c].to_numpy().reshape(side, side) for c in ("theta_a", "theta_b", "cost"))
        ax.pcolormesh(a, b, z, cmap=DIVERGING, norm=norm, shading="gouraud")
        ax.contour(a, b, z, levels=8, colors=[INK], linewidths=0.4, alpha=0.30,
                   linestyles="solid")
        ax.set_title(f"{loc} cost,  n = {n} qubits", loc="left", pad=6)
        ax.annotate(f"std = {z.std():.1e}\nrange = {z.ptp():.1e}", (0.03, 0.95),
                    xycoords="axes fraction", va="top", fontsize=7.5, color=INK2,
                    bbox=dict(fc=SURFACE, ec="none", alpha=0.8, pad=2.5))
        ins = ax.inset_axes([0.71, 0.04, 0.26, 0.26])
        ins.pcolormesh(a, b, z, cmap=DIVERGING, shading="gouraud")  # autoscaled residual structure
        ins.set_xticks([]), ins.set_yticks([])
        for s in ins.spines.values():
            s.set_color(AXIS)
        ax.set_xticks([0, np.pi, 2 * np.pi], ["0", "$\\pi$", "$2\\pi$"])
        ax.set_yticks([0, np.pi, 2 * np.pi], ["0", "$\\pi$", "$2\\pi$"])
    for ax in axes[1]:
        ax.set_xlabel("$\\theta_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$\\theta_{P/2}$")
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DIVERGING, norm=norm), ax=axes,
                      fraction=0.03, pad=0.02)
    cb.set_label("cost  $C(\\theta)$", color=INK2)
    cb.outline.set_visible(False)
    fig.suptitle(f"What a barren plateau looks like  ({SHORT[lc['ansatz']].lower()} ansatz, "
                 f"{lc['depth']} layers)", x=0.02, ha="left", fontsize=13, fontweight="600")
    fig.text(0.02, 0.925, "All four panels share one colour scale, so the flattening is visible "
             "rather than normalised away. Widening the circuit from 4 to 10 qubits drains the "
             "landscape; the inset rescales each panel to its own range.",
             color=INK2, fontsize=8.5)
    _save(fig, "fig6_landscape_flattening")


# --------------------------------------------------------------------------- #
# 7. report cards
# --------------------------------------------------------------------------- #
def _report_scores(expr: pd.DataFrame, grad: pd.DataFrame, n: int, depth: int) -> pd.DataFrame:
    """Five design axes, each rescaled so 1 is the best value observed in the sweep."""
    e = expr[(expr.n_qubits == n) & (expr.depth == depth)].set_index("ansatz")
    g = grad[(grad.n_qubits == n) & (grad.depth == depth)]
    piv = g.pivot_table(index="ansatz", columns="locality", values="var_max")
    haar_q = e.loc["haar", "mw_entanglement"]

    def norm(s, invert=False):
        s = -np.log10(np.clip(s, 1e-12, None)) if invert else s
        return (s - s.min()) / (s.max() - s.min() + 1e-12)

    scores = pd.DataFrame({
        "Expressibility": norm(e.loc[ORDER, "kl"], invert=True),
        "Parameter\neconomy": norm(-e.loc[ORDER, "n_params"]),
        "Gradient scale\n(local cost)": norm(np.log10(piv.loc[ORDER, "local"] + 1e-30)),
        "Gradient scale\n(global cost)": norm(np.log10(piv.loc[ORDER, "global"] + 1e-30)),
        "Entangling\ncapability": (e.loc[ORDER, "mw_entanglement"] / haar_q).clip(0, 1),
    })
    return scores.clip(0, 1)


def fig_report_cards(expr: pd.DataFrame, grad: pd.DataFrame, n: int = 6, depth: int = 4) -> None:
    """One radar card per ansatz; the grey envelope is the best value on each axis."""
    scores = _report_scores(expr, grad, n, depth)
    ang = np.linspace(0, 2 * np.pi, scores.shape[1], endpoint=False)
    loop = np.append(ang, ang[0])
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 8.8), subplot_kw={"projection": "polar"})
    for ax, key in zip(axes.ravel(), ORDER):
        v = np.append(scores.loc[key].to_numpy(), scores.loc[key].iloc[0])
        ax.fill(loop, np.ones_like(loop), color=GRID, alpha=0.55, lw=0)
        ax.plot(loop, v, color=get(key).color, lw=2)
        ax.fill(loop, v, color=get(key).color, alpha=0.28, lw=0)
        ax.scatter(ang, scores.loc[key], s=26, color=get(key).color, ec=SURFACE, lw=1.0, zorder=5)
        ax.set_theta_offset(np.pi / 2)  # first axis at twelve o'clock
        ax.set_xticks(ang, list(scores.columns), fontsize=7, color=INK2)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0], [""] * 4)
        ax.set_ylim(0, 1.06)
        ax.spines["polar"].set_color(AXIS)
        ax.grid(color=GRID, lw=0.7)
        ax.set_title(SHORT[key], color=get(key).color, fontsize=10.5, fontweight="700", pad=18)
    fig.suptitle(f"Ansatz report cards  ({n} qubits, {depth} layers)", x=0.02, y=0.985,
                 ha="left", fontsize=13, fontweight="600")
    fig.text(0.02, 0.945, "Each axis is rescaled across the six families so the outer ring is the "
             "best value observed and the grey field is that ideal; no family fills it. Gradient "
             "scale is the value at this size, not how fast it decays with width.",
             color=INK2, fontsize=8.5)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.86, bottom=0.05, hspace=0.42, wspace=0.5)
    _save(fig, "fig7_report_cards")


# --------------------------------------------------------------------------- #
# 8. noise-induced flattening
# --------------------------------------------------------------------------- #
def fig_noise(noise: pd.DataFrame, expr: pd.DataFrame, locality: str = "local") -> None:
    """Depth helps until the hardware stops it.

    The noiseless studies push towards depth; a depolarising channel after every
    gate pushes back, because the gradient decays with the gate count rather than
    the qubit count (Wang et al. 2021). Purity is the mechanism made visible: it
    is the fraction of the state that has survived decoherence. The vertical rule
    is the depth each family needs in order to be expressive at all, so the gap
    between it and the curve's collapse is the whole design margin.
    """
    main = noise[noise.n_qubits == noise.n_qubits.min()]
    keys = [k for k in ORDER if k in set(main.ansatz)]
    rates = sorted(main.noise.unique())
    ramp = BLUE_RAMP[3::4][: len(rates)]
    e = expr[expr.n_qubits == main.n_qubits.iloc[0]]
    band = e[e.ansatz == "haar"].kl.max()
    fig, axes = plt.subplots(2, len(keys), figsize=(3.1 * len(keys), 6.6),
                             sharex=True, gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    for ax in axes[0, 1:]:
        ax.sharey(axes[0, 0])  # one decade scale across the row: the depth of the fall is the point
    for c, key in enumerate(keys):
        top, bot = axes[0, c], axes[1, c]
        for i, p in enumerate(rates):
            g = main[(main.ansatz == key) & (main.noise == p) &
                     (main.locality == locality)].sort_values("depth")
            lab = "noiseless" if p == 0 else f"p = {p:g}"
            top.plot(g.depth, g.var_max, color=ramp[i], marker="o", ms=4.5,
                     mec=SURFACE, mew=0.8, label=lab)
            bot.plot(g.depth, g.purity, color=ramp[i], marker="o", ms=3.5,
                     mec=SURFACE, mew=0.6)
        conv = e[(e.ansatz == key) & (e.kl <= band)].depth
        if len(conv):
            for ax in (top, bot):
                ax.axvline(conv.min(), color=INK, lw=1.3, ls=(0, (4, 3)), zorder=0)
            top.annotate("expressive\nfrom here", (conv.min(), 0.03), xycoords=("data", "axes fraction"),
                         xytext=(4, 0), textcoords="offset points", fontsize=7, color=INK2)
        top.set_yscale("log")
        _chip_title(top, key)
        _grid(top), _grid(bot)
        bot.set_ylim(0, 1.05)
        bot.set_xlabel("layers $L$")
        if c == 0:
            top.set_ylabel("$\\mathrm{Var}_\\theta[\\partial C]$")
            bot.set_ylabel("purity $\\mathrm{Tr}[\\rho^2]$")
        else:
            top.tick_params(labelleft=False)
    axes[0, -1].legend(loc="lower left", fontsize=7.5)
    fig.suptitle(f"Depth pays until noise takes it back  (4 qubits, {locality} cost)",
                 x=0.02, ha="left", fontsize=13, fontweight="600")
    fig.text(0.02, 0.925, "Depolarising channel after every gate. Without noise the gradient is "
             "flat in depth, so nothing opposes adding layers; with it the decay is exponential in "
             "the gate count, and the purity row shows why. The dashed rule is the depth at which "
             "the family first reaches the Haar band.", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    _save(fig, "fig8_noise_depth_budget")


# --------------------------------------------------------------------------- #
# 9. practical reach
# --------------------------------------------------------------------------- #
def fig_practical_reach(ceiling: pd.DataFrame, expr: pd.DataFrame, noise: pd.DataFrame,
                        depth: int = 8) -> None:
    """What the exponents mean in qubits and in shots."""
    budgets = sorted(ceiling.shots.unique())
    ramp = BLUE_RAMP[3::4]
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2),
                            gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.24})

    # (a) trainable width ceiling per ansatz and cost
    d = ceiling[ceiling.depth == depth].copy()
    d["row"] = d.ansatz + "|" + d.locality
    rows = [f"{k}|{loc}" for k in ORDER for loc in ("local", "global") if f"{k}|{loc}" in set(d.row)]
    y = {r: i for i, r in enumerate(rows)}
    for i, N in enumerate(budgets):
        s = d[d.shots == N]
        axes[0].barh([y[r] + (i - 1) * 0.26 for r in s.row], s.max_width, height=0.24,
                     color=ramp[i], lw=0, label=f"$10^{{{int(np.log10(N))}}}$ shots")
    # colour here means shot budget, so the rows stay text-only to avoid a second meaning
    axes[0].set_yticks(list(y.values()), [f"{SHORT[r.split('|')[0]]}, {r.split('|')[1]}"
                                          for r in y], fontsize=8)
    axes[0].axvline(10, color=INK, lw=1.2, ls=(0, (4, 3)))
    axes[0].annotate("simulated here", (10, len(rows) - 0.4), xytext=(4, 0),
                     textcoords="offset points", fontsize=7.5, color=INK)
    axes[0].set_xlabel("qubits before one gradient falls below the shot-noise floor")
    axes[0].set_title(f"Extrapolated trainable width  (L = {depth})", loc="left", pad=6)
    axes[0].set_xlim(0, d.max_width.max() * 1.12)
    axes[0].invert_yaxis()
    _grid(axes[0], "x")
    axes[0].legend(loc="lower right", fontsize=7.5)

    # (b) the usable depth window: expressible enough, still above the gradient floor
    floor, e = 1e-3, expr[expr.n_qubits == 4]
    band = e[e.ansatz == "haar"].kl.max()
    keys = [k for k in ORDER if k in set(noise.ansatz)]
    rates = sorted(noise.noise.unique())
    deepest = noise.depth.max()
    for i, key in enumerate(keys):
        conv = e[(e.ansatz == key) & (e.kl <= band)].depth
        if not len(conv):
            axes[1].annotate("never reaches the Haar band", (0.5, i), fontsize=7.5,
                             color=MUTED, va="center", style="italic")
            continue
        lo = conv.min()
        for j, p in enumerate(rates):
            g = noise[(noise.ansatz == key) & (noise.noise == p) &
                      (noise.locality == "local")].sort_values("depth")
            ok = g[g.var_max >= floor].depth
            hi = ok.max() if len(ok) else -np.inf
            yj = i + (j - 1) * 0.26
            label = ("noiseless" if p == 0 else f"p = {p:g}") if i == 0 else None
            if hi < lo:  # noise closes the window before the ansatz is expressive
                axes[1].plot([lo], [yj], marker="x", ms=7, mew=1.8, color=ramp[j],
                             zorder=3, label=label)
                axes[1].annotate("no window", (lo, yj), xytext=(8, 0), fontsize=6.5,
                                 textcoords="offset points", va="center", color=ramp[j])
                continue
            axes[1].plot([lo, hi], [yj, yj], color=ramp[j], lw=7, solid_capstyle="butt",
                         zorder=2, label=label)
            if hi < deepest:
                axes[1].plot([hi], [yj], marker="|", ms=9, color=INK2, mew=1.4, zorder=3)
        axes[1].plot([lo, lo], [i - 0.42, i + 0.42], color=INK, lw=1.6, zorder=4)
    axes[1].set_yticks(range(len(keys)), [SHORT[k] for k in keys], fontsize=8)
    axes[1].set_xlabel("layers $L$")
    axes[1].set_xlim(0, deepest + 0.6)
    axes[1].set_ylim(len(keys) - 0.5, -0.5)
    axes[1].set_title("Usable depth window at 4 qubits", loc="left", pad=6)
    _grid(axes[1], "x")
    axes[1].legend(loc="lower right", fontsize=7.5)

    fig.suptitle("From exponents to a design budget", x=0.02, ha="left",
                 fontsize=13, fontweight="600")
    fig.text(0.02, 0.925, "Left: solving Var $=1/N$ for the width at which a gradient is lost in "
             "shot noise, extrapolating the fits of Figure 3; a missing row is a cost with no "
             "measurable decay, which is the good case. Right: each bar runs from the shallowest "
             f"depth reaching the Haar band (black rule) to the deepest still holding Var $\\geq "
             f"10^{{{int(np.log10(floor))}}}$.", color=INK2, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    _save(fig, "fig9_practical_reach")


# --------------------------------------------------------------------------- #
def build_all(cfg: dict) -> None:
    from .studies import predictor

    _style()
    read = lambda name: pd.read_csv(DATA / f"{name}.csv")
    expr, grad = read("expressibility"), read("gradients")
    decay, land, hist = read("decay_rates"), read("landscape"), read("fidelity_histograms")
    noise, ceiling = read("noise"), read("shot_ceiling")
    fig_fidelity_spectrum(hist)
    fig_haar_convergence(expr)
    fig_gradient_scaling(grad, decay)
    fig_plateau_frontier(grad)
    fig_expressibility_trainability(predictor(expr, decay, 4))
    fig_landscape(land, cfg)
    fig_report_cards(expr, grad)
    fig_noise(noise, expr)
    fig_practical_reach(ceiling, expr, noise)
