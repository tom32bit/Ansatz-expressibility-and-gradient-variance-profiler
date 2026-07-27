"""Checks on the density-matrix path and the practical extrapolations."""

import numpy as np
import pandas as pd
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from ansatz_profiler import circuits, studies
from ansatz_profiler.ansatze import get

ANSATZ, N, L = get("hardware_efficient"), 3, 2


def _theta(seed=0):
    return np.random.default_rng(seed).uniform(0, circuits.TWO_PI, ANSATZ.n_params(N, L))


def test_noiseless_density_matrix_path_matches_the_state_vector_path():
    """noise=0.0 routes through default.mixed and must reproduce default.qubit exactly."""
    t = _theta()
    pure, mixed = (circuits.cost_fn(ANSATZ, N, L, "global", noise=x) for x in (None, 0.0))
    assert float(mixed(t)) == pytest.approx(float(pure(t)), abs=1e-10)
    g_pure = qml.grad(pure)(pnp.array(t, requires_grad=True))
    g_mixed = qml.grad(mixed)(pnp.array(t, requires_grad=True))
    assert np.allclose(g_pure, g_mixed, atol=1e-9)


@pytest.mark.parametrize("locality", ["global", "local"])
def test_depolarising_noise_shrinks_the_cost_monotonically(locality):
    t = _theta(1)
    values = [abs(float(circuits.cost_fn(ANSATZ, N, L, locality, noise=p)(t)))
              for p in (0.0, 0.01, 0.05, 0.2)]
    assert values == sorted(values, reverse=True)


def test_purity_is_one_without_noise_and_falls_towards_the_maximally_mixed_value():
    rng = np.random.default_rng(2)
    clean = circuits.sample_purity(ANSATZ, N, L, 4, rng, 0.0)
    noisy = circuits.sample_purity(ANSATZ, N, 8, 4, np.random.default_rng(2), 0.15)
    assert clean == pytest.approx(1.0, abs=1e-9)
    assert 2**-N <= noisy < clean


def test_noisy_gradients_have_the_expected_shape_and_are_damped():
    rng = np.random.default_rng(3)
    clean = circuits.sample_gradients(ANSATZ, N, L, "global", 8, rng, noise=0.0)
    noisy = circuits.sample_gradients(ANSATZ, N, L, "global", 8, np.random.default_rng(3),
                                      noise=0.1)
    assert clean.shape == noisy.shape == (8, ANSATZ.n_params(N, L))
    assert np.abs(noisy).max() < np.abs(clean).max()


def test_noise_study_covers_both_grids():
    cfg = {"seed": 5, "noise": {
        "ansatze": ["hardware_efficient"], "n_qubits": [3], "depths": [1, 2],
        "rates": [0.0, 0.05], "localities": ["global", "local"], "samples": 4,
        "purity_samples": 2,
        "width_check": {"ansatz": "two_design", "n_qubits": 4, "depths": [2], "rate": 0.02}}}
    df = studies.noise(cfg)
    assert len(df) == 1 * 1 * 2 * 2 * 2 + 1 * 2
    assert set(df.n_qubits) == {3, 4}
    assert df.purity.between(0, 1 + 1e-12).all()
    assert np.allclose(df[df.noise == 0].purity, 1.0, atol=1e-9)
    assert (df[df.noise > 0].purity < 1.0).all()


def test_shot_ceiling_inverts_the_decay_fit():
    """n* must satisfy the fitted law Var(n*) = 1/N exactly."""
    decay = pd.DataFrame([dict(ansatz="a", depth=4, locality="local", decay_rate=1.0,
                               log2_intercept=-2.0, r2=1.0)])
    out = studies.shot_ceiling(decay, budgets=(2**10,))
    n_star = out.max_width.iloc[0]
    assert n_star == pytest.approx(8.0)
    assert 2.0 ** (-2.0 - 1.0 * n_star) == pytest.approx(1 / 2**10)


def test_shot_ceiling_and_shots_required_are_inverses():
    decay = pd.DataFrame([dict(ansatz="a", depth=8, locality="local", decay_rate=0.9,
                               log2_intercept=-1.5, r2=0.99)])
    n = 40
    log10_shots = float(studies.shots_required(decay, widths=(n,)).log10_shots.iloc[0])
    back = studies.shot_ceiling(decay, budgets=(10**log10_shots,)).max_width.iloc[0]
    assert back == pytest.approx(n, rel=1e-9)


def test_poor_fits_are_excluded_from_the_extrapolation():
    decay = pd.DataFrame([
        dict(ansatz="good", depth=8, locality="local", decay_rate=1.0, log2_intercept=0.0, r2=0.99),
        dict(ansatz="noisy", depth=8, locality="local", decay_rate=1.0, log2_intercept=0.0, r2=0.4),
        dict(ansatz="flat", depth=8, locality="local", decay_rate=-0.1, log2_intercept=0.0, r2=0.99),
    ])
    assert set(studies.shot_ceiling(decay).ansatz) == {"good"}
