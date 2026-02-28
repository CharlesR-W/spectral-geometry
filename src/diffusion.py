"""Gram matrix, Laplacian variants, and diffusion map computations."""
import numpy as np
from scipy.spatial.distance import pdist, squareform


def median_bandwidth(X: np.ndarray) -> float:
    """Compute median heuristic bandwidth for RBF kernel."""
    dists = pdist(X, metric="sqeuclidean")
    return float(np.sqrt(np.median(dists) / 2.0))


def gram_rbf(X: np.ndarray, sigma: float | None = None) -> np.ndarray:
    """RBF (Gaussian) kernel matrix. K_ij = exp(-||x_i - x_j||^2 / (2*sigma^2))."""
    if sigma is None:
        sigma = median_bandwidth(X)
    sq_dists = squareform(pdist(X, metric="sqeuclidean"))
    return np.exp(-sq_dists / (2.0 * sigma**2))


def laplacian_unnormalized(K: np.ndarray) -> np.ndarray:
    """L = D - K."""
    D = np.diag(K.sum(axis=1))
    return D - K


def laplacian_symmetric(K: np.ndarray) -> np.ndarray:
    """L_sym = I - D^{-1/2} K D^{-1/2}."""
    d = K.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(d)
    normalized = K * np.outer(d_inv_sqrt, d_inv_sqrt)
    return np.eye(len(K)) - normalized


def laplacian_random_walk(K: np.ndarray) -> np.ndarray:
    """L_rw = I - D^{-1} K (random walk Laplacian)."""
    d = K.sum(axis=1)
    M = K / d[:, np.newaxis]
    return np.eye(len(K)) - M


def diffusion_map(
    K: np.ndarray,
    n_components: int = 10,
    t: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute diffusion map embedding from kernel matrix.

    Returns (embedding, eigenvalues, eigenvectors) where:
    - embedding: (n, n_components) diffusion coordinates scaled by lambda^t
    - eigenvalues: (n_components,) top eigenvalues of Markov matrix (descending, excluding trivial 1)
    - eigenvectors: (n, n_components) corresponding eigenvectors
    """
    d = K.sum(axis=1)
    M = K / d[:, np.newaxis]  # Markov matrix
    d_sqrt = np.sqrt(d)
    d_inv_sqrt = 1.0 / d_sqrt
    M_sym = K * np.outer(d_inv_sqrt, d_inv_sqrt)

    eigenvalues, eigenvectors_sym = np.linalg.eigh(M_sym)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors_sym = eigenvectors_sym[:, idx]

    eigenvectors = eigenvectors_sym * d_inv_sqrt[:, np.newaxis]

    eigenvalues = eigenvalues[1 : n_components + 1]
    eigenvectors = eigenvectors[:, 1 : n_components + 1]

    embedding = eigenvectors * (eigenvalues[np.newaxis, :] ** t)

    return embedding, eigenvalues, eigenvectors
