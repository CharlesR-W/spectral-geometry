import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.entk import SimpleMLP, compute_entk


def test_simple_mlp_forward():
    model = SimpleMLP(input_dim=784, hidden_dim=64, output_dim=10)
    x = torch.randn(32, 784)
    y = model(x)
    assert y.shape == (32, 10)


def test_compute_entk_shape_and_symmetry():
    model = SimpleMLP(input_dim=20, hidden_dim=16, output_dim=3)
    X = torch.randn(50, 20)
    K = compute_entk(model, X)
    assert K.shape == (50, 50)
    np.testing.assert_allclose(K, K.T, atol=1e-5)


def test_compute_entk_positive_semidefinite():
    model = SimpleMLP(input_dim=20, hidden_dim=16, output_dim=3)
    X = torch.randn(30, 20)
    K = compute_entk(model, X)
    eigenvalues = np.linalg.eigvalsh(K)
    assert eigenvalues.min() >= -1e-6
