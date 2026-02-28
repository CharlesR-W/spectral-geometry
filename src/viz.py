"""Spectral visualization helpers."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_eigenvalue_comparison(
    eigs_gram: np.ndarray,
    eigs_laplacian: np.ndarray,
    laplacian_type: str = "random_walk",
    max_k: int = 100,
) -> Figure:
    """Side-by-side eigenvalue spectra of Gram and Laplacian matrices."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    k = min(max_k, len(eigs_gram))

    # Gram eigenvalues (descending)
    ax = axes[0]
    ax.semilogy(range(k), eigs_gram[:k], "o-", markersize=2, color="#4ecdc4")
    ax.set_title("Gram (K) eigenvalues")
    ax.set_xlabel("Index")
    ax.set_ylabel("Eigenvalue")

    # Laplacian eigenvalues (ascending)
    ax = axes[1]
    ax.semilogy(range(k), eigs_laplacian[:k], "o-", markersize=2, color="#ff6b6b")
    ax.set_title(f"Laplacian ({laplacian_type}) eigenvalues")
    ax.set_xlabel("Index")
    ax.set_ylabel("Eigenvalue")

    # Direct comparison: scatter plot
    ax = axes[2]
    n = min(len(eigs_gram), len(eigs_laplacian), k)
    ax.scatter(eigs_gram[:n], eigs_laplacian[:n], s=10, alpha=0.6, color="#ffe66d")
    ax.set_xlabel("Gram eigenvalue")
    ax.set_ylabel("Laplacian eigenvalue")
    ax.set_title("Gram vs Laplacian")

    fig.tight_layout()
    return fig


def plot_eigenvectors_as_images(
    eigenvectors: np.ndarray,
    n_show: int = 10,
    image_shape: tuple[int, int] = (28, 28),
) -> Figure:
    """Visualize top eigenvectors reshaped as images."""
    n_show = min(n_show, eigenvectors.shape[1])
    fig, axes = plt.subplots(2, n_show // 2, figsize=(n_show * 1.2, 3))
    axes = axes.flatten()
    for i in range(n_show):
        v = eigenvectors[:, i].reshape(image_shape)
        axes[i].imshow(v, cmap="RdBu_r")
        axes[i].set_title(f"v_{i+1}", fontsize=8)
        axes[i].axis("off")
    fig.tight_layout()
    return fig


def plot_diffusion_embedding(
    embedding: np.ndarray,
    labels: np.ndarray,
    dims: tuple[int, int] = (0, 1),
) -> Figure:
    """2D scatter of diffusion coordinates, colored by label."""
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        embedding[:, dims[0]],
        embedding[:, dims[1]],
        c=labels,
        cmap="tab10",
        s=5,
        alpha=0.6,
    )
    ax.set_xlabel(f"Diffusion coordinate {dims[0]+1}")
    ax.set_ylabel(f"Diffusion coordinate {dims[1]+1}")
    fig.colorbar(scatter, label="Digit")
    fig.tight_layout()
    return fig


def plot_spectral_decay_loglog(
    spectra: dict[str, np.ndarray],
    max_k: int = 200,
) -> Figure:
    """Log-log plot of eigenvalue decay for multiple spectra."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#4ecdc4", "#ff6b6b", "#ffe66d", "#a8e6cf"]
    for i, (name, eigs) in enumerate(spectra.items()):
        k = min(max_k, len(eigs))
        positive = eigs[:k][eigs[:k] > 0]
        ax.loglog(range(1, len(positive) + 1), positive, "o-",
                  markersize=2, label=name, color=colors[i % len(colors)])
    ax.set_xlabel("Index")
    ax.set_ylabel("Eigenvalue")
    ax.legend()
    ax.set_title("Spectral decay (log-log)")
    fig.tight_layout()
    return fig
