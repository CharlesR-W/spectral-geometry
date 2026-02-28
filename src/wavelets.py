"""Graph wavelet analysis via PyGSP."""
import numpy as np
from pygsp import graphs, filters
from sklearn.neighbors import kneighbors_graph
from scipy import sparse


def build_knn_graph(
    X: np.ndarray,
    k: int = 10,
    compute_fourier: bool = True,
) -> graphs.Graph:
    """Build a PyGSP graph from k-NN adjacency of data X.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
    k : number of nearest neighbors
    compute_fourier : if True, compute the full Fourier basis (O(N^3)).
        For large graphs (N > ~1000), set False and the graph will
        only estimate lmax, which suffices for wavelet filtering.

    Returns
    -------
    G : pygsp.graphs.Graph
    """
    A = kneighbors_graph(X, n_neighbors=k, mode="distance", include_self=False)
    A = 0.5 * (A + A.T)  # symmetrize

    # Convert distance to affinity: RBF with median heuristic
    A_dense = A.toarray()
    nonzero = A_dense[A_dense > 0]
    sigma = float(np.median(nonzero))
    A_affinity = A_dense.copy()
    mask = A_affinity > 0
    A_affinity[mask] = np.exp(-A_affinity[mask] ** 2 / (2 * sigma**2))

    G = graphs.Graph(sparse.csr_matrix(A_affinity))
    if compute_fourier:
        G.compute_fourier_basis()
    else:
        G.estimate_lmax()
    return G


def heat_wavelet_filterbank(
    G: graphs.Graph,
    scales: list[float] | None = None,
) -> list[np.ndarray]:
    """Apply heat kernel wavelet filterbank at multiple scales.

    Returns list of coefficient matrices, one per scale.
    Each has shape (n_nodes, n_nodes) -- columns are wavelet
    coefficients centred at each node.

    Parameters
    ----------
    G : pygsp.graphs.Graph  (must have Fourier basis or lmax estimated)
    scales : diffusion times for the heat kernels.
        Defaults to [1.0, 2.0, 5.0, 10.0, 20.0].
    """
    if scales is None:
        scales = [1.0, 2.0, 5.0, 10.0, 20.0]

    f = filters.Heat(G, scale=scales)
    I = np.eye(G.N)
    coefficients = f.filter(I)

    # PyGSP 0.6.x returns shape (N, N, Nf) as a 3-d ndarray
    if isinstance(coefficients, np.ndarray) and coefficients.ndim == 3:
        return [coefficients[:, :, i] for i in range(coefficients.shape[2])]
    # Fallback: already a list of arrays
    return coefficients
