"""MNIST data loading with stratified subsampling."""
import numpy as np
from sklearn.datasets import fetch_openml


def load_mnist_stratified(
    n_per_class: int = 500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Load MNIST with balanced stratified subsample.

    Returns X (n_total, 784) float64 in [0, 1] and y (n_total,) int labels.
    """
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X_full, y_full = mnist.data.astype(np.float64), mnist.target.astype(int)
    X_full /= 255.0

    rng = np.random.default_rng(seed)
    indices = []
    for digit in range(10):
        mask = y_full == digit
        digit_indices = np.where(mask)[0]
        chosen = rng.choice(digit_indices, size=n_per_class, replace=False)
        indices.append(chosen)

    indices = np.concatenate(indices)
    rng.shuffle(indices)
    return X_full[indices], y_full[indices]
