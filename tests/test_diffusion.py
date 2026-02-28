import numpy as np
from src.diffusion import (
    gram_rbf,
    laplacian_unnormalized,
    laplacian_symmetric,
    laplacian_random_walk,
    median_bandwidth,
)


def _make_data(n=100, d=10, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d))


def test_gram_rbf_shape_and_symmetry():
    X = _make_data()
    K = gram_rbf(X, sigma=1.0)
    assert K.shape == (100, 100)
    np.testing.assert_allclose(K, K.T)


def test_gram_rbf_diagonal_ones():
    X = _make_data()
    K = gram_rbf(X, sigma=1.0)
    np.testing.assert_allclose(np.diag(K), 1.0)


def test_gram_rbf_positive():
    X = _make_data()
    K = gram_rbf(X, sigma=1.0)
    assert np.all(K >= 0)


def test_median_bandwidth():
    X = _make_data()
    sigma = median_bandwidth(X)
    assert sigma > 0


def test_laplacian_unnormalized_row_sum_zero():
    X = _make_data()
    K = gram_rbf(X, sigma=1.0)
    L = laplacian_unnormalized(K)
    row_sums = L.sum(axis=1)
    np.testing.assert_allclose(row_sums, 0.0, atol=1e-12)


def test_laplacian_symmetric_eigenvalues_in_range():
    X = _make_data(n=50)
    K = gram_rbf(X, sigma=1.0)
    L = laplacian_symmetric(K)
    eigenvalues = np.linalg.eigvalsh(L)
    assert eigenvalues.min() >= -1e-10
    assert eigenvalues.max() <= 2.0 + 1e-10


def test_laplacian_random_walk_row_stochastic():
    X = _make_data(n=50)
    K = gram_rbf(X, sigma=1.0)
    L = laplacian_random_walk(K)
    row_sums = L.sum(axis=1)
    np.testing.assert_allclose(row_sums, 0.0, atol=1e-12)


def test_gram_laplacian_spectral_relationship():
    """Verify mu_i(L_rw) = 1 - lambda_i(Markov) where Markov = D^{-1}K."""
    X = _make_data(n=50)
    K = gram_rbf(X, sigma=1.0)
    D = np.diag(K.sum(axis=1))
    M = np.linalg.solve(D, K)

    L_rw = laplacian_random_walk(K)

    eigs_M = np.sort(np.linalg.eigvalsh(M))[::-1]
    eigs_L = np.sort(np.linalg.eigvalsh(L_rw))

    np.testing.assert_allclose(eigs_L, 1.0 - eigs_M, atol=1e-10)
