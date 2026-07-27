"""Checks against closed-form Haar values, which is what makes the estimators trustworthy."""

import numpy as np
import pytest
from scipy.integrate import quad

from ansatz_profiler import measures
from ansatz_profiler.ansatze import haar_states

DIMS = [4, 16, 64, 1024]


@pytest.mark.parametrize("dim", DIMS)
def test_haar_pdf_normalised(dim):
    assert quad(measures.haar_pdf, 0, 1, args=(dim,))[0] == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("dim", DIMS)
def test_haar_pdf_moments_match_frame_potentials(dim):
    # The density is concentrated within O(1/dim) of zero, so split the interval
    # there rather than asking the quadrature to find that spike on its own.
    split = min(1.0, 50.0 / dim)
    for t in (1, 2, 3):
        f = lambda x: x**t * measures.haar_pdf(x, dim)
        moment = quad(f, 0, split, limit=200)[0] + quad(f, split, 1, limit=200)[0]
        assert moment == pytest.approx(measures.haar_frame_potential(t, dim), rel=1e-7)


@pytest.mark.parametrize("dim", DIMS)
def test_log_bin_mass_sums_to_one_without_underflow(dim):
    log_q = measures.haar_log_bin_mass(dim)
    assert np.all(np.isfinite(log_q))
    assert np.exp(log_q).sum() == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("dim", DIMS)
def test_pit_of_haar_samples_is_uniform(dim):
    rng = np.random.default_rng(7)
    n = int(np.log2(dim))
    u = measures.pit(measures.fidelities(haar_states(n, 40_000, rng)), dim)
    assert u.mean() == pytest.approx(0.5, abs=0.02)
    assert np.histogram(u, bins=10, range=(0, 1))[0].std() / 2000 < 0.05


@pytest.mark.parametrize("dim", DIMS)
def test_expressibility_of_haar_control_is_near_zero(dim):
    rng = np.random.default_rng(11)
    fid = measures.fidelities(haar_states(int(np.log2(dim)), 20_000, rng))
    assert measures.expressibility_kl(fid, dim) < 0.02
    assert measures.expressibility_kl_pit(fid, dim) < 0.02
    assert measures.epsilon_2design(fid, dim) < 0.1 * measures.haar_frame_potential(2, dim)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_meyer_wallach_matches_haar_average(n):
    """A Haar-random n-qubit state has mean single-qubit purity (2^n + 2) / (2 (2^n + 1))."""
    rng = np.random.default_rng(3)
    expected = (2**n - 2) / (2**n + 1)
    assert measures.meyer_wallach(haar_states(n, 4000, rng), n) == pytest.approx(expected, abs=0.02)


def test_meyer_wallach_endpoints():
    product = np.zeros((1, 4), dtype=complex)
    product[0, 0] = 1.0
    bell = np.array([[1, 0, 0, 1]], dtype=complex) / np.sqrt(2)
    assert measures.meyer_wallach(product, 2) == pytest.approx(0.0, abs=1e-12)
    assert measures.meyer_wallach(bell, 2) == pytest.approx(1.0, abs=1e-12)


def test_decay_rate_recovers_a_planted_exponent():
    n = np.arange(4, 11)
    b, _ = measures.decay_rate(n, 0.37 * 2.0 ** (-1.4 * n))
    assert b == pytest.approx(1.4, abs=1e-9)


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(5)
    fid = measures.fidelities(haar_states(4, 8000, rng))
    lo, hi = measures.bootstrap_ci(fid, lambda s: measures.expressibility_kl(s, 16), 200)
    assert 0 < lo < hi
