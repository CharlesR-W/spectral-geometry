import numpy as np
from src.data import load_mnist_stratified


def test_load_mnist_stratified_shape():
    X, y = load_mnist_stratified(n_per_class=50)
    assert X.shape == (500, 784)
    assert y.shape == (500,)


def test_load_mnist_stratified_balanced():
    X, y = load_mnist_stratified(n_per_class=50)
    unique, counts = np.unique(y, return_counts=True)
    assert len(unique) == 10
    assert all(c == 50 for c in counts)


def test_load_mnist_stratified_normalized():
    X, y = load_mnist_stratified(n_per_class=50)
    assert X.min() >= 0.0
    assert X.max() <= 1.0
