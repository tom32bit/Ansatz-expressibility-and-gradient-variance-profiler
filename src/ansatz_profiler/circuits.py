"""Batched state and gradient sampling on top of PennyLane's ``default.qubit``.

Two primitives carry the whole profiler:

``sample_states``     draws parameter vectors uniformly from ``[0, 2*pi)`` and
                      returns the resulting state vectors, using PennyLane's
                      parameter broadcasting so a whole batch costs one
                      simulation.

``sample_gradients``  returns the full parameter Jacobian for a batch of random
                      parameter vectors. Because batch elements are independent,
                      one reverse-mode pass over ``sum_b C(theta_b)`` yields
                      ``dC_b/dtheta_b,k`` for every b and k at once, which is
                      what makes the width sweep tractable.

Cost observables follow the global-versus-local distinction of Cerezo et al.
2021: a global ``Z^{(x)n}`` string, whose gradient decays exponentially at any
depth, against a 2-local ``Z_0 Z_1``, which survives to logarithmic depth.

Passing ``noise=p`` switches to density-matrix simulation with a depolarising
channel of strength ``p`` after every gate, the model behind the noise-induced
barren plateaus of Wang et al. 2021. That path runs one sample at a time:
``default.mixed`` does not support parameter broadcasting through diagonal
gates, so the batching trick above does not apply there.

References
----------
[Bergholm18] V. Bergholm et al., arXiv:1811.04968 (PennyLane).
[Schuld19] M. Schuld et al., Phys. Rev. A 99, 032331 (2019).
[Cerezo21] M. Cerezo et al., Nat. Commun. 12, 1791 (2021).
[McClean18] J. R. McClean et al., Nat. Commun. 9, 4812 (2018).
[Wang21] S. Wang et al., Nat. Commun. 12, 6961 (2021).
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from .ansatze import Ansatz

__all__ = ["observable", "state_fn", "cost_fn", "purity_fn", "sample_states",
           "sample_gradients", "sample_purity"]

TWO_PI = 2.0 * np.pi


def observable(n: int, locality: str) -> qml.operation.Operator:
    """``Z^{(x)n}`` for ``locality='global'``, ``Z_0 Z_1`` for ``'local'``."""
    wires = range(n) if locality == "global" else range(min(2, n))
    return qml.prod(*(qml.PauliZ(w) for w in wires))


def _device(n: int, noise: float | None):
    return qml.device("default.qubit" if noise is None else "default.mixed", wires=n)


def _depolarise(circuit, noise: float | None):
    """Insert a depolarising channel after every gate on every wire it touches."""
    if not noise:
        return circuit
    return qml.transforms.insert(circuit, qml.DepolarizingChannel, noise, position="all")


def state_fn(ansatz: Ansatz, n: int, L: int):
    @qml.qnode(_device(n, None))
    def circuit(p):
        ansatz.build(p, n, L)
        return qml.state()

    return circuit


def cost_fn(ansatz: Ansatz, n: int, L: int, locality: str, noise: float | None = None):
    obs = observable(n, locality)

    @qml.qnode(_device(n, noise), diff_method="backprop")
    def circuit(p):
        ansatz.build(p, n, L)
        return qml.expval(obs)

    return _depolarise(circuit, noise)


def purity_fn(ansatz: Ansatz, n: int, L: int, noise: float):
    """Global purity ``Tr[rho^2]``, the decoherence budget the gradients feel."""

    @qml.qnode(_device(n, noise))
    def circuit(p):
        ansatz.build(p, n, L)
        return qml.purity(wires=range(n))

    return _depolarise(circuit, noise)


def _draw(ansatz: Ansatz, n: int, L: int, size: int, rng) -> np.ndarray:
    return rng.uniform(0.0, TWO_PI, size=(size, ansatz.n_params(n, L)))


def _chunks(size: int, chunk: int):
    return [(s, min(s + chunk, size)) for s in range(0, size, chunk)]


def sample_states(ansatz: Ansatz, n: int, L: int, size: int, rng,
                  chunk: int = 512) -> np.ndarray:
    """Batch of state vectors, shape ``(size, 2**n)``."""
    if not ansatz.is_circuit:
        return ansatz.states(n, size, rng)
    circuit, theta = state_fn(ansatz, n, L), _draw(ansatz, n, L, size, rng)
    return np.concatenate([np.asarray(circuit(theta[a:b])) for a, b in _chunks(size, chunk)])


def sample_gradients(ansatz: Ansatz, n: int, L: int, locality: str, size: int, rng,
                     chunk: int = 64, noise: float | None = None) -> np.ndarray:
    """Parameter Jacobian ``dC/dtheta`` over random parameters, shape ``(size, P)``."""
    circuit = cost_fn(ansatz, n, L, locality, noise)
    theta = _draw(ansatz, n, L, size, rng)
    if noise is not None:  # density-matrix path: no broadcasting, one sample at a time
        grad = qml.grad(circuit)
        return np.array([np.asarray(grad(pnp.array(t, requires_grad=True))) for t in theta])
    grad = qml.grad(lambda t: qml.math.sum(circuit(t)))
    return np.concatenate(
        [np.asarray(grad(pnp.array(theta[a:b], requires_grad=True))) for a, b in _chunks(size, chunk)]
    )


def sample_purity(ansatz: Ansatz, n: int, L: int, size: int, rng, noise: float) -> float:
    """Mean ``Tr[rho^2]`` over random parameters."""
    circuit = purity_fn(ansatz, n, L, noise)
    return float(np.mean([float(circuit(t)) for t in _draw(ansatz, n, L, size, rng)]))
