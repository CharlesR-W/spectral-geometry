"""Empirical Neural Tangent Kernel computation."""

import numpy as np
import torch
import torch.nn as nn
from torch.func import jacrev, functional_call


class SimpleMLP(nn.Module):
    """Simple MLP for MNIST classification."""

    def __init__(self, input_dim: int = 784, hidden_dim: int = 256, output_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def compute_entk(
    model: nn.Module,
    X: torch.Tensor,
    batch_size: int = 100,
) -> np.ndarray:
    """Compute empirical NTK matrix: Theta_ij = <grad_theta f(x_i), grad_theta f(x_j)>.

    Uses torch.func for efficient Jacobian computation via functional_call.
    Returns numpy array of shape (n, n).
    """
    model.eval()
    params = dict(model.named_parameters())

    def fnet_single(params_dict, x):
        """Functional forward pass for a single input using functional_call."""
        return functional_call(model, params_dict, (x.unsqueeze(0),)).squeeze(0)

    # Compute Jacobians: J[i] = d f(x_i) / d theta
    n = X.shape[0]
    jacobians = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = X[start:end]

        batch_jacs = []
        for x in batch:
            jac_dict = jacrev(fnet_single)(params, x)
            flat = []
            for name in sorted(jac_dict.keys()):
                flat.append(jac_dict[name].reshape(jac_dict[name].shape[0], -1))
            batch_jacs.append(torch.cat(flat, dim=1))

        jacobians.append(torch.stack(batch_jacs))

    J = torch.cat(jacobians, dim=0)  # (n, output_dim, n_params)

    # NTK: Theta_ij = sum_k J[i,k,:] . J[j,k,:]
    J_flat = J.reshape(n, -1).detach().numpy()
    K = J_flat @ J_flat.T

    return K


def train_mlp(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 50,
    lr: float = 0.01,
    weight_decay: float = 0.0,
    checkpoint_every: int = 10,
) -> list[dict]:
    """Train MLP and return list of checkpoint dicts with state_dict + metrics."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    checkpoints = []
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(X_train)
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()

        acc = (output.argmax(dim=1) == y_train).float().mean().item()

        if (epoch + 1) % checkpoint_every == 0 or epoch == 0:
            checkpoints.append({
                "epoch": epoch + 1,
                "loss": loss.item(),
                "accuracy": acc,
                "state_dict": {k: v.clone() for k, v in model.state_dict().items()},
            })

    return checkpoints
