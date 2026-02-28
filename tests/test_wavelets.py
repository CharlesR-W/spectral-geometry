import numpy as np
from src.wavelets import build_knn_graph, heat_wavelet_filterbank


def test_build_knn_graph_shape():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 10))
    G = build_knn_graph(X, k=10)
    assert G.N == 200


def test_build_knn_graph_no_fourier():
    """estimate_lmax path (for large graphs)."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 10))
    G = build_knn_graph(X, k=10, compute_fourier=False)
    assert G.N == 200
    assert G.lmax is not None


def test_heat_wavelet_filterbank():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 10))
    G = build_knn_graph(X, k=10)
    scales = [1.0, 5.0, 10.0]
    coefficients = heat_wavelet_filterbank(G, scales=scales)
    # Heat filter in PyGSP may or may not add a lowpass component
    assert len(coefficients) >= len(scales)
    for c in coefficients:
        assert c.shape[0] == 200


def test_heat_wavelet_default_scales():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((200, 10))
    G = build_knn_graph(X, k=10)
    coefficients = heat_wavelet_filterbank(G)
    # Default is 5 scales
    assert len(coefficients) >= 5
    for c in coefficients:
        assert c.shape == (200, 200)
