"""Statistical descriptors of an ansatz: expressibility, 2-design distance,
entangling capability, and gradient-variance decay.

Expressibility (Sim et al. 2019) compares the distribution of pairwise state
fidelities produced by an ansatz against the distribution induced by the Haar
measure. For a Hilbert space of dimension ``N = 2**n``, two independent Haar
states have fidelity ``F = |<psi|phi>|^2`` distributed as

    P_Haar(F) = (N - 1) (1 - F)**(N - 2),      F in [0, 1],

a Beta(1, N-1) law (Zyczkowski & Sommers 2005). The descriptor is the
Kullback-Leibler divergence of the sampled histogram from that law; smaller
means "closer to Haar", i.e. more expressive.

The same fidelity samples also give the frame potentials
``F_t = E[|<psi|phi>|^(2t)]``, whose Haar values are ``t! (N-1)! / (N+t-1)!``.
The ``t = 2`` residual ``eps_2 = |F_2 - F_2^Haar|`` measures how far the ensemble
is from a state 2-design; this is precisely the quantity that Holmes et al. 2022
tie to the magnitude of cost-function gradients.

Entangling capability uses the Meyer-Wallach measure in Brennen's single-qubit
purity form, ``Q = 2 (1 - (1/n) sum_k Tr[rho_k^2])``.

References
----------
[Zyczkowski05] K. Zyczkowski, H.-J. Sommers, Phys. Rev. A 71, 032313 (2005).
[MeyerWallach02] D. A. Meyer, N. R. Wallach, J. Math. Phys. 43, 4273 (2002).
[Brennen03] G. K. Brennen, Quantum Inf. Comput. 3, 619 (2003).
[Sim19] S. Sim, P. D. Johnson, A. Aspuru-Guzik, Adv. Quantum Technol. 2, 1900070 (2019).
[McClean18] J. R. McClean et al., Nat. Commun. 9, 4812 (2018).
[Holmes22] Z. Holmes, K. Sharma, M. Cerezo, P. J. Coles, PRX Quantum 3, 010313 (2022).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

__all__ = [
    "haar_pdf", "haar_cdf", "haar_log_bin_mass", "haar_frame_potential",
    "fidelities", "expressibility_kl", "pit", "expressibility_kl_pit",
    "frame_potential", "epsilon_2design", "meyer_wallach", "decay_rate",
    "bootstrap_ci",
]

N_BINS = 75   # uniform fidelity bins, following Sim et al. 2019
PIT_BINS = 50  # equal-mass bins on the transformed axis (see ``pit``)


def haar_pdf(f: np.ndarray, dim: int) -> np.ndarray:
    """Density of the fidelity between two independent Haar-random pure states."""
    return (dim - 1) * (1.0 - f) ** (dim - 2)


def haar_cdf(f: np.ndarray, dim: int) -> np.ndarray:
    return 1.0 - (1.0 - f) ** (dim - 1)


def haar_frame_potential(t: int, dim: int) -> float:
    """``t! (N-1)! / (N+t-1)!`` -- the t-th Haar moment of the fidelity."""
    return float(np.exp(gammaln(t + 1) + gammaln(dim) - gammaln(dim + t)))


def fidelities(states: np.ndarray) -> np.ndarray:
    """Fidelities of disjoint state pairs, ``|<psi_2i|psi_2i+1>|^2``."""
    a, b = states[0::2], states[1::2]
    m = min(len(a), len(b))
    return np.abs(np.sum(a[:m].conj() * b[:m], axis=1)) ** 2


def haar_log_bin_mass(dim: int, bins: int = N_BINS) -> np.ndarray:
    """Log Haar probability of each uniform fidelity bin.

    Evaluating ``CDF(b) - CDF(a)`` directly cancels to zero once ``(1-a)**(N-1)``
    drops below machine epsilon, which happens in the upper bins for n >= 4.
    Working in log space keeps every bin finite and the KL estimator well posed.
    """
    edges = np.linspace(0.0, 1.0, bins + 1)
    with np.errstate(divide="ignore"):
        lo = (dim - 1) * np.log1p(-edges[:-1])
        ratio = (dim - 1) * np.log1p(-edges[1:]) - lo
        return lo + np.log1p(-np.exp(ratio))


def expressibility_kl(fid: np.ndarray, dim: int, bins: int = N_BINS) -> float:
    """KL(P_ansatz || P_Haar) over a uniform binning of the fidelity axis.

    Lower is more expressive. The estimator is positively biased at finite
    sample size, so results are only meaningful against the ``haar`` control
    evaluated with the same sample count (see ``studies.expressibility``).
    """
    p = np.histogram(fid, bins=bins, range=(0.0, 1.0))[0] / len(fid)
    nz = p > 0
    return float(np.sum(p[nz] * (np.log(p[nz]) - haar_log_bin_mass(dim, bins)[nz])))


def pit(fid: np.ndarray, dim: int) -> np.ndarray:
    """Probability-integral transform ``u = CDF_Haar(F)``, uniform under Haar.

    Mapping fidelities through their own Haar CDF turns "distance from Haar" into
    "distance from uniform on [0, 1]", which is both easier to read off a plot and
    numerically better conditioned: every reference bin carries equal mass instead
    of the reference density collapsing below machine precision in the upper bins.
    """
    return haar_cdf(fid, dim)


def expressibility_kl_pit(fid: np.ndarray, dim: int, bins: int = PIT_BINS) -> float:
    """Expressibility under equal-mass binning, ``log(B) - H(p)``.

    Same divergence as :func:`expressibility_kl`, estimated on the transformed
    axis. Reported alongside the uniform-bin value because the latter is the
    published convention while this one is the numerically robust estimator.
    """
    p = np.histogram(pit(fid, dim), bins=bins, range=(0.0, 1.0))[0] / len(fid)
    nz = p > 0
    return float(np.log(bins) + np.sum(p[nz] * np.log(p[nz])))


def frame_potential(fid: np.ndarray, t: int = 2) -> float:
    """Empirical ``E[F^t]``, the t-th frame potential of the state ensemble."""
    return float(np.mean(fid**t))


def epsilon_2design(fid: np.ndarray, dim: int) -> float:
    """Distance to a state 2-design, ``|F_2 - F_2^Haar|`` (Holmes et al. 2022)."""
    return abs(frame_potential(fid, 2) - haar_frame_potential(2, dim))


def meyer_wallach(states: np.ndarray, n: int) -> float:
    """Mean Meyer-Wallach entanglement ``Q`` over a batch of state vectors."""
    psi = states.reshape(len(states), *([2] * n))
    purities = np.empty((len(states), n))
    for k in range(n):
        a = np.moveaxis(psi, k + 1, 1).reshape(len(states), 2, -1)
        rho = a @ a.conj().transpose(0, 2, 1)  # single-qubit reduced states
        purities[:, k] = np.real(np.einsum("bij,bji->b", rho, rho))
    return float(np.mean(2.0 * (1.0 - purities.mean(axis=1))))


def decay_rate(widths: np.ndarray, variances: np.ndarray) -> tuple[float, float]:
    """Fit ``Var ~ c * 2**(-b n)``; return ``(b, intercept)`` in log2 units.

    A barren plateau corresponds to ``b > 0`` growing with system size; the
    ``b ~ 1`` line is the canonical exponential decay of McClean et al. 2018.
    """
    ok = variances > 0
    if ok.sum() < 2:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(widths[ok], np.log2(variances[ok]), 1)
    return -float(slope), float(intercept)


def bootstrap_ci(sample: np.ndarray, stat, n_boot: int = 400, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for an arbitrary scalar statistic."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sample), size=(n_boot, len(sample)))
    draws = np.array([stat(sample[i]) for i in idx])
    return tuple(np.quantile(draws, [alpha / 2, 1 - alpha / 2]).tolist())
