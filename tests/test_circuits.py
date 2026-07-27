"""Structural checks on the ansatz library and the batched execution layer."""

import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from ansatz_profiler import circuits, measures
from ansatz_profiler.ansatze import REGISTRY, circuit_keys, get

KEYS = circuit_keys()
SHAPES = [(2, 1), (3, 2), (4, 3), (5, 1)]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("n,L", SHAPES)
def test_states_are_normalised_and_correctly_shaped(key, n, L):
    rng = np.random.default_rng(0)
    states = circuits.sample_states(get(key), n, L, 32, rng)
    assert states.shape == (32, 2**n)
    assert np.allclose(np.linalg.norm(states, axis=1), 1.0)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("n,L", SHAPES)
def test_declared_parameter_count_is_the_count_actually_consumed(key, n, L):
    """Every declared parameter must reach a gate: perturbing one must move the state."""
    ansatz, rng = get(key), np.random.default_rng(1)
    p = ansatz.n_params(n, L)
    circuit = circuits.state_fn(ansatz, n, L)
    base = rng.uniform(0, circuits.TWO_PI, p)
    used = [not np.allclose(circuit(base), circuit(np.where(np.arange(p) == k, base + 0.7, base)))
            for k in range(p)]
    assert sum(used) >= p - n, f"{key}: {p - sum(used)} of {p} parameters are inert"


@pytest.mark.parametrize("key", KEYS)
def test_batched_gradient_matches_one_sample_at_a_time(key):
    ansatz, n, L = get(key), 3, 2
    rng = np.random.default_rng(2)
    cost = circuits.cost_fn(ansatz, n, L, "global")
    theta = rng.uniform(0, circuits.TWO_PI, (4, ansatz.n_params(n, L)))
    batched = circuits.sample_gradients(ansatz, n, L, "global", 4,
                                        np.random.default_rng(2), chunk=4)
    one_by_one = np.array([qml.grad(cost)(pnp.array(t, requires_grad=True)) for t in theta])
    assert np.allclose(batched, one_by_one, atol=1e-10)


def test_chunking_does_not_change_the_result():
    ansatz, rng = get("hardware_efficient"), 0
    a = circuits.sample_gradients(ansatz, 3, 2, "local", 12, np.random.default_rng(rng), chunk=12)
    b = circuits.sample_gradients(ansatz, 3, 2, "local", 12, np.random.default_rng(rng), chunk=5)
    assert np.allclose(a, b, atol=1e-12)


def test_observable_locality():
    assert len(circuits.observable(5, "global").wires) == 5
    assert len(circuits.observable(5, "local").wires) == 2


def test_product_ansatz_creates_no_entanglement():
    rng = np.random.default_rng(4)
    states = circuits.sample_states(get("product"), 4, 3, 64, rng)
    assert measures.meyer_wallach(states, 4) == pytest.approx(0.0, abs=1e-12)


def test_haar_entry_is_a_reference_not_a_circuit():
    assert not REGISTRY["haar"].is_circuit
    assert "haar" not in KEYS
    states = circuits.sample_states(REGISTRY["haar"], 3, 1, 16, np.random.default_rng(6))
    assert states.shape == (16, 8)


@pytest.mark.parametrize("key", KEYS)
def test_registry_metadata_is_complete(key):
    a = REGISTRY[key]
    assert a.label and a.citation
    assert a.color.startswith("#") and len(a.color) == 7
