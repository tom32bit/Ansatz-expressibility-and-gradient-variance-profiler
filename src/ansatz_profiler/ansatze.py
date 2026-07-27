"""A small, deliberately diverse library of parameterised quantum circuits (PQCs).

Every ansatz exposes the *same* interface: a flat parameter vector of length
``n_params(n_qubits, n_layers)``, optionally carrying a leading broadcast axis.
That uniformity is what lets the profiler sweep width, depth and ansatz family
with a single code path.

Circuit families and their sources
----------------------------------
``product``               Rotation-only reference with no entanglers; the
                          expressibility floor (Sim et al. 2019, circuit 1).
``sim9``                  Circuit 9 of Sim et al. 2019: Hadamards, a CZ chain,
                          then a layer of RX.
``sim19``                 Circuit 19 of Sim et al. 2019: RX/RZ plus a ring of
                          controlled-RX; one of their most expressive
                          low-parameter circuits.
``hardware_efficient``    RY/RZ plus a CNOT ring (Kandala et al. 2017).
``strongly_entangling``   General SU(2) rotations plus CNOTs at a layer-dependent
                          range (Schuld et al. 2020).
``two_design``            Simplified 2-design: alternating brickwork of CZ + RY
                          blocks, the ansatz used in the barren-plateau analyses
                          of Cerezo et al. 2021.
``haar``                  Not a circuit. Exact Haar-random states, used as the
                          statistical control that calibrates the finite-sample
                          floor of the expressibility estimator.

References
----------
[Kandala17] A. Kandala et al., Nature 549, 242 (2017).
[Sim19]     S. Sim, P. D. Johnson, A. Aspuru-Guzik,
            Adv. Quantum Technol. 2, 1900070 (2019).
[Schuld20]  M. Schuld et al., Phys. Rev. A 101, 032308 (2020).
[Cerezo21]  M. Cerezo et al., Nat. Commun. 12, 1791 (2021).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pennylane as qml

__all__ = ["Ansatz", "REGISTRY", "get", "circuit_keys", "haar_states"]


# --------------------------------------------------------------------------- #
# layout helpers
# --------------------------------------------------------------------------- #
def _ring(n: int) -> list[tuple[int, int]]:
    """Nearest-neighbour ring; degenerates to a single pair for n = 2."""
    return [(0, 1)] if n == 2 else [(i, (i + 1) % n) for i in range(n)]


def _brick(n: int, parity: int) -> list[tuple[int, int]]:
    """Even (parity 0) or odd (parity 1) rungs of a brickwork chain."""
    return [(i, i + 1) for i in range(parity, n - 1, 2)]


def _view(p, layer: int, count: int, offset: int):
    """Slice ``count`` parameters of a layer out of a (possibly batched) vector."""
    return p[..., offset + layer * count : offset + (layer + 1) * count]


def _rot(w, gates: Sequence[Callable], wires: Sequence[int]) -> None:
    """Apply ``gates[j]`` to ``wires[k]`` with angle ``w[..., j * len(wires) + k]``."""
    for j, gate in enumerate(gates):
        for k, wire in enumerate(wires):
            gate(w[..., j * len(wires) + k], wires=wire)


# --------------------------------------------------------------------------- #
# circuit families
# --------------------------------------------------------------------------- #
def _product(p, n: int, L: int) -> None:
    for l in range(L):
        _rot(_view(p, l, 2 * n, 0), (qml.RY, qml.RZ), range(n))


def _sim9(p, n: int, L: int) -> None:
    for l in range(L):
        for i in range(n):
            qml.Hadamard(wires=i)
        for a, b in _brick(n, 0) + _brick(n, 1):
            qml.CZ(wires=[a, b])
        _rot(_view(p, l, n, 0), (qml.RX,), range(n))


def _sim19(p, n: int, L: int) -> None:
    for l in range(L):
        w = _view(p, l, 3 * n, 0)
        _rot(w, (qml.RX, qml.RZ), range(n))
        for k, (a, b) in enumerate(_ring(n)):
            qml.CRX(w[..., 2 * n + k], wires=[b, a])


def _hardware_efficient(p, n: int, L: int) -> None:
    for l in range(L):
        _rot(_view(p, l, 2 * n, 0), (qml.RY, qml.RZ), range(n))
        for a, b in _ring(n):
            qml.CNOT(wires=[a, b])


def _strongly_entangling(p, n: int, L: int) -> None:
    for l in range(L):
        _rot(_view(p, l, 3 * n, 0), (qml.RZ, qml.RY, qml.RZ), range(n))
        r = 1 + l % max(n - 1, 1)
        for i in range(n):
            qml.CNOT(wires=[i, (i + r) % n])


def _two_design(p, n: int, L: int) -> None:
    """Initial RY layer, then brickwork blocks of CZ followed by RY on the pair."""
    _rot(p[..., :n], (qml.RY,), range(n))
    for l in range(L):
        w, k = _view(p, l, 2 * (n - 1), n), 0
        for parity in (0, 1):
            for a, b in _brick(n, parity):
                qml.CZ(wires=[a, b])
                qml.RY(w[..., k], wires=a)
                qml.RY(w[..., k + 1], wires=b)
                k += 2


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Ansatz:
    """Metadata plus the circuit constructor for one PQC family."""

    key: str
    label: str
    citation: str
    n_params: Callable[[int, int], int]
    build: Callable | None = None  # None marks a non-circuit reference ensemble
    states: Callable | None = None  # direct state sampler (used by ``haar``)
    color: str = "#7d8590"
    min_qubits: int = 2

    @property
    def is_circuit(self) -> bool:
        return self.build is not None


def haar_states(n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``size`` Haar-random pure states of ``n`` qubits (Ginibre + normalise)."""
    dim = 2**n
    z = rng.normal(size=(size, dim)) + 1j * rng.normal(size=(size, dim))
    return z / np.linalg.norm(z, axis=1, keepdims=True)


REGISTRY: dict[str, Ansatz] = {
    a.key: a
    for a in (
        Ansatz("product", "Product (no entanglers)", "Sim et al. 2019, circuit 1",
               lambda n, L: 2 * n * L, _product, color="#2a78d6"),
        Ansatz("sim9", "Sim-9 (H / CZ chain / RX)", "Sim et al. 2019, circuit 9",
               lambda n, L: n * L, _sim9, color="#eb6834"),
        Ansatz("sim19", "Sim-19 (RX-RZ / CRX ring)", "Sim et al. 2019, circuit 19",
               lambda n, L: 3 * n * L, _sim19, color="#1baf7a"),
        Ansatz("hardware_efficient", "Hardware-efficient (RY-RZ / CNOT ring)",
               "Kandala et al. 2017", lambda n, L: 2 * n * L, _hardware_efficient,
               color="#eda100"),
        Ansatz("strongly_entangling", "Strongly-entangling layers",
               "Schuld et al. 2020", lambda n, L: 3 * n * L, _strongly_entangling,
               color="#e87ba4"),
        Ansatz("two_design", "Simplified 2-design (brickwork)",
               "Cerezo et al. 2021", lambda n, L: n + 2 * (n - 1) * L, _two_design,
               color="#008300"),
        Ansatz("haar", "Haar random states (control)",
               "Zyczkowski & Sommers 2005", lambda n, L: 0, None, haar_states,
               color="#898781"),
    )
}


def get(key: str) -> Ansatz:
    return REGISTRY[key]


def circuit_keys() -> list[str]:
    """Registry keys that correspond to an actual parameterised circuit."""
    return [k for k, a in REGISTRY.items() if a.is_circuit]
