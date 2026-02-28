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


def center_gram(K: np.ndarray) -> np.ndarray:
    """Double-center kernel matrix: K_c = HKH where H = I - 11^T/n.

    After centering, the eigenvalues correspond to kernel PCA variances.
    The raw (uncentered) kernel's top eigenvalue is dominated by the mean.
    """
    n = len(K)
    row_mean = K.mean(axis=1, keepdims=True)
    col_mean = K.mean(axis=0, keepdims=True)
    total_mean = K.mean()
    return K - row_mean - col_mean + total_mean


def alpha_normalize(K: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Coifman-Lafon alpha-normalization for density-independent diffusion.

    K^(alpha)_ij = K_ij / (q_i^alpha * q_j^alpha)  where q_i = sum_j K_ij.

    alpha=0: standard (density-dependent, our default Laplacians)
    alpha=0.5: Fokker-Planck operator
    alpha=1: Laplace-Beltrami approximation (density-independent)

    Reference: Coifman & Lafon, "Diffusion Maps," ACHA (2006), Section 2.2
    """
    q = K.sum(axis=1)
    q_alpha = q ** alpha
    return K / np.outer(q_alpha, q_alpha)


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
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute diffusion map embedding from kernel matrix.

    Uses alpha-normalization (Coifman-Lafon) to correct for sampling density.
    alpha=1 (default) gives the Laplace-Beltrami approximation.

    Returns (embedding, eigenvalues, eigenvectors) where:
    - embedding: (n, n_components) diffusion coordinates scaled by lambda^t
    - eigenvalues: (n_components,) top eigenvalues of Markov matrix (descending, excluding trivial 1)
    - eigenvectors: (n, n_components) corresponding eigenvectors
    """
    K_a = alpha_normalize(K, alpha) if alpha > 0 else K
    d = K_a.sum(axis=1)
    M = K_a / d[:, np.newaxis]  # Markov matrix on alpha-normalized kernel
    d_sqrt = np.sqrt(d)
    d_inv_sqrt = 1.0 / d_sqrt
    M_sym = K_a * np.outer(d_inv_sqrt, d_inv_sqrt)

    eigenvalues, eigenvectors_sym = np.linalg.eigh(M_sym)

    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors_sym = eigenvectors_sym[:, idx]

    eigenvectors = eigenvectors_sym * d_inv_sqrt[:, np.newaxis]

    eigenvalues = eigenvalues[1 : n_components + 1]
    eigenvectors = eigenvectors[:, 1 : n_components + 1]

    embedding = eigenvectors * (eigenvalues[np.newaxis, :] ** t)

    return embedding, eigenvalues, eigenvectors


def fit_powerlaw(eigenvalues: np.ndarray, k_min: int = 2, k_max: int | None = None) -> dict:
    """Fit power law lambda_k = C * k^{-alpha} to sorted eigenvalues (descending).

    Uses linear regression in log-log space over the range [k_min, k_max].
    Returns dict with alpha, C, k_min, k_max, r_squared, and scaling law predictions.

    Reference: Maloney, Roberts & Sully, "A Solvable Model of Neural Scaling Laws" (2022)
    """
    eigs = np.asarray(eigenvalues)
    # k_min, k_max are 1-indexed ranks: rank 1 = largest eigenvalue = eigs[0]
    if k_max is None:
        # Auto-detect: find where eigenvalues drop below 0.1% of max, or use all
        threshold = eigs[0] * 0.001
        above = np.where(eigs > threshold)[0]
        k_max = min(len(above), len(eigs)) if len(above) > k_min else len(eigs)

    k_max = min(k_max, len(eigs))
    ks = np.arange(k_min, k_max + 1, dtype=float)
    vals = eigs[k_min - 1 : k_max]  # rank k -> index k-1

    # Filter positive values for log
    mask = vals > 0
    log_k = np.log(ks[mask])
    log_v = np.log(vals[mask])

    # Linear regression: log(lambda) = log(C) - alpha * log(k)
    slope, intercept = np.polyfit(log_k, log_v, 1)
    alpha = -slope
    C = np.exp(intercept)

    # R-squared
    log_v_pred = intercept + slope * log_k
    ss_res = np.sum((log_v - log_v_pred) ** 2)
    ss_tot = np.sum((log_v - np.mean(log_v)) ** 2)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # Scaling law predictions (Maloney-Roberts-Sully)
    beta_resolution = (alpha - 1) / alpha if alpha > 1 else 0.0
    beta_source_s1 = alpha / (alpha + 1)

    return {
        "alpha": alpha,
        "C": C,
        "k_min": k_min,
        "k_max": k_max,
        "r_squared": r_squared,
        "beta_resolution": beta_resolution,  # L(n) ~ n^{-beta}, resolution-limited
        "beta_source_s1": beta_source_s1,    # L(n) ~ n^{-beta}, source condition s=1
    }
