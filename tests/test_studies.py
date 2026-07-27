"""End-to-end checks on the sweep drivers, run on a deliberately tiny grid."""

import numpy as np
import pytest

from ansatz_profiler import studies

TINY = {
    "seed": 1234,
    "ansatze": ["product", "hardware_efficient"],
    "expressibility": {"n_qubits": [3], "depths": [1, 2], "samples": 400, "bootstrap": 20,
                       "include_haar_control": True,
                       "width_scan": {"n_qubits": [2], "depths": [2]}},
    "gradients": {"n_qubits": [2, 3, 4, 5, 6], "depths": [1, 2],
                  "localities": ["global", "local"], "samples": 24, "chunk": 12},
    "landscape": {"ansatz": "hardware_efficient", "n_qubits": [2, 3], "depth": 2,
                  "localities": ["global"], "resolution": 5},
}


@pytest.fixture(scope="module")
def sweeps():
    out = studies.expressibility(TINY)
    return out["expressibility"], out["fidelity_histograms"], studies.gradients(TINY)


def test_expressibility_covers_the_union_of_both_grids(sweeps):
    expr, _, _ = sweeps
    assert set(map(tuple, expr[["n_qubits", "depth"]].drop_duplicates().to_numpy().tolist())) == {
        (3, 1), (3, 2), (2, 2)}
    assert set(expr.ansatz) == {"product", "hardware_efficient", "haar"}
    assert (expr.kl >= 0).all() and (expr.kl_pit >= 0).all()
    assert expr.mw_entanglement.between(0, 1).all()


def test_histograms_integrate_to_one(sweeps):
    _, hist, _ = sweeps
    per_config = hist.groupby(["ansatz", "n_qubits", "depth"]).density.sum()
    assert np.allclose(per_config, len(hist.u_left.unique()), rtol=1e-9)


def test_gradient_sweep_is_complete_and_finite(sweeps):
    _, _, grad = sweeps
    assert len(grad) == 2 * 5 * 2 * 2
    assert np.isfinite(grad[["var_mean", "var_max", "var_first"]].to_numpy()).all()
    assert (grad.var_max >= grad.var_mean).all()
    assert grad.frac_null.between(0, 1).all()


def test_decay_fit_is_signed_the_right_way(sweeps):
    _, _, grad = sweeps
    d = studies.decay_table(grad, "var_max")
    product = d[(d.ansatz == "product") & (d.locality == "global")]
    assert (product.decay_rate > 0).all(), "a global cost must decay with width"


def test_landscape_grid_is_square_per_configuration():
    land = studies.landscape(TINY)
    for _, g in land.groupby(["n_qubits", "locality"]):
        assert len(g) == 25
    assert land.cost.abs().max() <= 1.0


def test_seeds_are_deterministic_and_configuration_specific():
    same = studies._rng(1, "a", 2).random(3), studies._rng(1, "a", 2).random(3)
    assert np.array_equal(*same)
    assert not np.array_equal(studies._rng(1, "a", 2).random(3), studies._rng(1, "a", 3).random(3))
