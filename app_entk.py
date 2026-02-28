# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy>=1.24",
#     "scipy>=1.10",
#     "scikit-learn>=1.3",
#     "matplotlib>=3.7",
#     "torch>=2.1",
#     "torchvision>=0.16",
# ]
#
# [tool.marimo]
# width = "medium"
# ///

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def setup():
    import sys
    import os
    import copy
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    import marimo as mo
    import torch
    from io import BytesIO

    # Ensure src is importable
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from src.data import load_mnist_stratified
    from src.diffusion import gram_rbf, laplacian_random_walk, median_bandwidth
    from src.entk import SimpleMLP, compute_entk, train_mlp

    plt.style.use("dark_background")

    COLORS = {
        "teal": "#4ecdc4",
        "coral": "#ff6b6b",
        "yellow": "#ffe66d",
        "mint": "#a8e6cf",
        "purple": "#c3aed6",
        "orange": "#ffaa5c",
    }

    def fig_to_image(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return mo.image(buf.read())

    return (
        COLORS,
        SimpleMLP,
        compute_entk,
        copy,
        fig_to_image,
        gram_rbf,
        laplacian_random_walk,
        load_mnist_stratified,
        median_bandwidth,
        mo,
        mpl,
        np,
        plt,
        torch,
        train_mlp,
    )


@app.cell(hide_code=True)
def title(mo):
    mo.md(
        r"""
        # eNTK Spectral Comparison

        Three-way comparison of spectral objects computed on the same MNIST subset:

        - **Gram matrix** (RBF kernel) - measures pairwise similarity in input space
        - **Graph Laplacian** (random walk) - encodes diffusion geometry
        - **Empirical Neural Tangent Kernel (eNTK)** - linearized view of what an MLP "sees"

        We compare their eigenvalue spectra to understand how each operator decomposes
        the data, and track how the eNTK spectrum evolves during training.
        """
    )


@app.cell(hide_code=True)
def load_data(mo, np, plt, fig_to_image, load_mnist_stratified):
    X, y = load_mnist_stratified(n_per_class=50)

    # Show a few sample digits
    _fig, _axes = plt.subplots(1, 10, figsize=(12, 1.5))
    for digit in range(10):
        _mask = np.where(y == digit)[0]
        _axes[digit].imshow(X[_mask[0]].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        _axes[digit].axis("off")
        _axes[digit].set_title(str(digit), fontsize=10)
    _fig.suptitle(f"MNIST samples ({len(X)} total, 50 per class)", fontsize=11)
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"### Data: {len(X)} MNIST samples (50 per class)"),
        mo.md(f"Shape: `{X.shape}` - using a small subset because eNTK is expensive."),
        fig_to_image(_fig),
    ])
    return X, y


@app.cell(hide_code=True)
def compute_gram_laplacian(mo, np, gram_rbf, laplacian_random_walk, median_bandwidth, X):
    # Compute RBF Gram matrix
    sigma = median_bandwidth(X)
    K = gram_rbf(X, sigma=sigma)

    # Compute random walk Laplacian
    L_rw = laplacian_random_walk(K)

    # Eigendecompose Gram (descending)
    eigs_gram_all = np.sort(np.linalg.eigvalsh(K))[::-1]

    # Eigendecompose Laplacian (ascending)
    eigs_lap_all = np.sort(np.linalg.eigvalsh(L_rw))

    # Also get eigenvectors for alignment analysis later
    _evals_K, evecs_K = np.linalg.eigh(K)
    _idx_K = np.argsort(_evals_K)[::-1]
    evecs_gram = evecs_K[:, _idx_K]

    mo.md(
        f"### Gram + Laplacian computed\n\n"
        f"- RBF Gram matrix K: `{K.shape}`, sigma = {sigma:.2f}\n"
        f"- Random walk Laplacian L_rw: `{L_rw.shape}`\n"
        f"- Gram top eigenvalue: {eigs_gram_all[0]:.2f}, "
        f"Laplacian smallest: {eigs_lap_all[0]:.6f}"
    )
    return K, L_rw, eigs_gram_all, eigs_lap_all, evecs_gram, sigma


@app.cell(hide_code=True)
def plot_gram_lap_spectra(mo, np, plt, fig_to_image, eigs_gram_all, eigs_lap_all, COLORS):
    _k = min(100, len(eigs_gram_all))

    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Gram eigenvalues
    _ax = _axes[0]
    _pos = eigs_gram_all[:_k][eigs_gram_all[:_k] > 0]
    _ax.semilogy(range(len(_pos)), _pos, "o-", markersize=3, color=COLORS["teal"])
    _ax.set_title("Gram (RBF) eigenvalues", fontsize=11)
    _ax.set_xlabel("Index")
    _ax.set_ylabel("Eigenvalue")

    # Laplacian eigenvalues
    _ax = _axes[1]
    _lap_pos = eigs_lap_all[1:_k + 1]  # skip trivial zero
    _lap_pos = _lap_pos[_lap_pos > 0]
    _ax.semilogy(range(len(_lap_pos)), _lap_pos, "o-", markersize=3, color=COLORS["coral"])
    _ax.set_title("Laplacian (random walk) eigenvalues", fontsize=11)
    _ax.set_xlabel("Index")
    _ax.set_ylabel("Eigenvalue")

    _fig.suptitle("Gram and Laplacian spectra (500 MNIST points)", fontsize=12)
    _fig.tight_layout()

    mo.vstack([
        mo.md("### Gram and Laplacian eigenvalue spectra"),
        fig_to_image(_fig),
    ])


@app.cell(hide_code=True)
def train_model(mo, np, plt, fig_to_image, copy, torch, SimpleMLP, train_mlp, X, y, COLORS):
    # Initialize model
    model = SimpleMLP(input_dim=784, hidden_dim=128, output_dim=10)

    # Save initial state before training
    init_state_dict = copy.deepcopy(model.state_dict())

    # Prepare data as tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # Train with checkpoints every 20 epochs
    checkpoints = train_mlp(
        model, X_tensor, y_tensor,
        epochs=100, checkpoint_every=20, lr=0.01,
    )

    # Extract training curves
    _epochs = [c["epoch"] for c in checkpoints]
    _losses = [c["loss"] for c in checkpoints]
    _accs = [c["accuracy"] for c in checkpoints]

    # Plot training curve
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4))

    _ax = _axes[0]
    _ax.plot(_epochs, _losses, "o-", color=COLORS["coral"], markersize=5)
    _ax.set_xlabel("Epoch")
    _ax.set_ylabel("Loss")
    _ax.set_title("Training loss")

    _ax = _axes[1]
    _ax.plot(_epochs, _accs, "o-", color=COLORS["teal"], markersize=5)
    _ax.set_xlabel("Epoch")
    _ax.set_ylabel("Accuracy")
    _ax.set_title("Training accuracy")
    _ax.set_ylim(0, 1.05)

    _fig.suptitle("MLP training (128 hidden, 100 epochs)", fontsize=12)
    _fig.tight_layout()

    mo.vstack([
        mo.md(
            f"### MLP Training\n\n"
            f"- Architecture: 784 -> 128 (ReLU) -> 10\n"
            f"- Final loss: {_losses[-1]:.4f}, accuracy: {_accs[-1]:.2%}\n"
            f"- Checkpoints at epochs: {_epochs}"
        ),
        fig_to_image(_fig),
    ])
    return X_tensor, checkpoints, init_state_dict, model


@app.cell(hide_code=True)
def compute_entk_init_final(
    mo, np, torch, copy, compute_entk, SimpleMLP, model, X_tensor,
    init_state_dict, checkpoints,
):
    # Compute eNTK at initialization
    _model_init = SimpleMLP(input_dim=784, hidden_dim=128, output_dim=10)
    _model_init.load_state_dict(copy.deepcopy(init_state_dict))
    entk_init = compute_entk(_model_init, X_tensor, batch_size=100)

    # Compute eNTK at final checkpoint (trained)
    _model_final = SimpleMLP(input_dim=784, hidden_dim=128, output_dim=10)
    _model_final.load_state_dict(copy.deepcopy(checkpoints[-1]["state_dict"]))
    entk_trained = compute_entk(_model_final, X_tensor, batch_size=100)

    # Eigendecompose both
    eigs_entk_init = np.sort(np.linalg.eigvalsh(entk_init))[::-1]
    eigs_entk_trained = np.sort(np.linalg.eigvalsh(entk_trained))[::-1]

    # Eigenvectors of trained eNTK (for alignment analysis)
    _evals_t, _evecs_t = np.linalg.eigh(entk_trained)
    _idx_t = np.argsort(_evals_t)[::-1]
    evecs_entk_trained = _evecs_t[:, _idx_t]

    mo.md(
        f"### eNTK computed\n\n"
        f"- **Init eNTK**: shape `{entk_init.shape}`, "
        f"top eigenvalue = {eigs_entk_init[0]:.2f}\n"
        f"- **Trained eNTK**: shape `{entk_trained.shape}`, "
        f"top eigenvalue = {eigs_entk_trained[0]:.2f}\n"
        f"- Spectral radius ratio (trained/init): "
        f"{eigs_entk_trained[0] / eigs_entk_init[0]:.2f}x"
    )
    return (
        eigs_entk_init,
        eigs_entk_trained,
        entk_init,
        entk_trained,
        evecs_entk_trained,
    )


@app.cell(hide_code=True)
def plot_entk_init_vs_trained(
    mo, np, plt, fig_to_image, eigs_entk_init, eigs_entk_trained, COLORS,
):
    _k = min(100, len(eigs_entk_init))

    _fig, _axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Linear scale
    _ax = _axes[0]
    _ax.plot(range(_k), eigs_entk_init[:_k], "o-", markersize=2,
             color=COLORS["purple"], label="Init", alpha=0.8)
    _ax.plot(range(_k), eigs_entk_trained[:_k], "o-", markersize=2,
             color=COLORS["orange"], label="Trained", alpha=0.8)
    _ax.set_xlabel("Index")
    _ax.set_ylabel("Eigenvalue")
    _ax.set_title("eNTK spectrum: init vs trained")
    _ax.legend()

    # Log-log scale
    _ax = _axes[1]
    _init_pos = eigs_entk_init[:_k][eigs_entk_init[:_k] > 0]
    _trained_pos = eigs_entk_trained[:_k][eigs_entk_trained[:_k] > 0]
    _ax.loglog(range(1, len(_init_pos) + 1), _init_pos, "o-", markersize=2,
               color=COLORS["purple"], label="Init", alpha=0.8)
    _ax.loglog(range(1, len(_trained_pos) + 1), _trained_pos, "o-", markersize=2,
               color=COLORS["orange"], label="Trained", alpha=0.8)
    _ax.set_xlabel("Index")
    _ax.set_ylabel("Eigenvalue")
    _ax.set_title("eNTK spectrum (log-log)")
    _ax.legend()

    _fig.tight_layout()

    mo.vstack([
        mo.md(
            "### eNTK spectrum: initialization vs trained\n\n"
            "Training concentrates spectral energy in the top eigendirections - "
            "the network learns to amplify task-relevant features while suppressing others."
        ),
        fig_to_image(_fig),
    ])


@app.cell(hide_code=True)
def three_way_comparison(
    mo, np, plt, fig_to_image,
    eigs_gram_all, eigs_lap_all, eigs_entk_init, eigs_entk_trained, COLORS,
):
    _k = min(200, len(eigs_gram_all))

    _fig, _ax = plt.subplots(figsize=(10, 6))

    # Gram eigenvalues (descending, positive)
    _gram_pos = eigs_gram_all[:_k][eigs_gram_all[:_k] > 0]
    _ax.loglog(range(1, len(_gram_pos) + 1), _gram_pos, "o-",
               markersize=2, color=COLORS["teal"], label="Gram (RBF)", alpha=0.9)

    # Laplacian: map to comparability via 1 - mu (these are already the Laplacian eigs,
    # so for the Markov matrix M, mu_i = 1 - lambda_i; plot the Markov eigs descending)
    _markov_eigs = 1.0 - eigs_lap_all  # Markov eigenvalues (descending since lap is ascending)
    _markov_eigs = np.sort(_markov_eigs)[::-1]
    _markov_pos = _markov_eigs[:_k][_markov_eigs[:_k] > 0]
    _ax.loglog(range(1, len(_markov_pos) + 1), _markov_pos, "o-",
               markersize=2, color=COLORS["coral"],
               label="Markov (1 - Laplacian eig)", alpha=0.9)

    # eNTK init
    _init_pos = eigs_entk_init[:_k][eigs_entk_init[:_k] > 0]
    _ax.loglog(range(1, len(_init_pos) + 1), _init_pos, "o-",
               markersize=2, color=COLORS["purple"], label="eNTK (init)", alpha=0.8)

    # eNTK trained
    _trained_pos = eigs_entk_trained[:_k][eigs_entk_trained[:_k] > 0]
    _ax.loglog(range(1, len(_trained_pos) + 1), _trained_pos, "o-",
               markersize=2, color=COLORS["orange"], label="eNTK (trained)", alpha=0.8)

    _ax.set_xlabel("Eigenvalue index", fontsize=11)
    _ax.set_ylabel("Eigenvalue", fontsize=11)
    _ax.set_title("Three-way spectral comparison (log-log)", fontsize=13)
    _ax.legend(fontsize=10)
    _ax.grid(True, alpha=0.3)
    _fig.tight_layout()

    mo.vstack([
        mo.md(
            "### Three-way spectral comparison\n\n"
            "All four spectra on the same log-log plot.  Key observations:\n\n"
            "- **Gram** and **Markov** spectra reflect input-space geometry "
            "(kernel bandwidth determines the scale)\n"
            "- **eNTK (init)** at random initialization has a flat, unstructured spectrum\n"
            "- **eNTK (trained)** develops a sharper spectral decay - "
            "the network has learned to concentrate on task-relevant directions\n"
            "- The decay rate encodes effective dimensionality: "
            "faster decay = data lives on a lower-dimensional manifold from the operator's perspective"
        ),
        fig_to_image(_fig),
    ])


@app.cell(hide_code=True)
def eigenvector_alignment(
    mo, np, plt, fig_to_image, evecs_gram, evecs_entk_trained, COLORS,
):
    # Compute overlap matrix: |<v_i(Gram), v_j(eNTK_trained)>| for top 20 eigenvectors
    _n_top = 20
    _V_gram = evecs_gram[:, :_n_top]      # (n, 20)
    _V_entk = evecs_entk_trained[:, :_n_top]  # (n, 20)

    # Overlap matrix: absolute inner products
    overlap = np.abs(_V_gram.T @ _V_entk)  # (20, 20)

    _fig, _ax = plt.subplots(figsize=(8, 7))
    _im = _ax.imshow(overlap, cmap="inferno", aspect="auto", vmin=0, vmax=1)
    _ax.set_xlabel("eNTK (trained) eigenvector index", fontsize=11)
    _ax.set_ylabel("Gram eigenvector index", fontsize=11)
    _ax.set_title("Eigenvector alignment: |<Gram v_i, eNTK v_j>|", fontsize=12)
    _ax.set_xticks(range(_n_top))
    _ax.set_yticks(range(_n_top))
    _ax.set_xticklabels(range(1, _n_top + 1), fontsize=8)
    _ax.set_yticklabels(range(1, _n_top + 1), fontsize=8)
    _fig.colorbar(_im, ax=_ax, shrink=0.8, label="Overlap")
    _fig.tight_layout()

    # Measure diagonal dominance
    _diag = np.diag(overlap)
    _diag_mean = np.mean(_diag)
    _off_diag = overlap[~np.eye(_n_top, dtype=bool)]
    _off_diag_mean = np.mean(_off_diag)

    mo.vstack([
        mo.md(
            "### Eigenvector alignment: Gram vs trained eNTK\n\n"
            "Each cell shows $|\\langle v_i^{\\text{Gram}}, v_j^{\\text{eNTK}}\\rangle|$ "
            "for the top 20 eigenvectors.\n\n"
            "- **Diagonal dominance** means the two operators share principal directions\n"
            "- **Off-diagonal spread** means the eNTK has rotated its representation away from "
            "the kernel geometry\n\n"
            f"Diagonal mean overlap: **{_diag_mean:.3f}**, "
            f"off-diagonal mean: **{_off_diag_mean:.3f}**, "
            f"ratio: **{_diag_mean / max(_off_diag_mean, 1e-10):.2f}x**"
        ),
        fig_to_image(_fig),
    ])
    return (overlap,)


@app.cell(hide_code=True)
def entk_evolution(
    mo, np, plt, fig_to_image, copy, torch, mpl,
    compute_entk, SimpleMLP, X_tensor, init_state_dict, checkpoints, COLORS,
):
    # Compute eNTK at initialization + each checkpoint
    # We already have init and final; compute intermediate ones
    _ckpt_epochs = [0] + [c["epoch"] for c in checkpoints]
    _ckpt_states = [init_state_dict] + [c["state_dict"] for c in checkpoints]

    # Subsample: init, then checkpoints (epoch 1, 20, 40, 60, 80, 100)
    # That's 7 points - but eNTK is expensive. Use all since they're already computed.
    entk_spectra = {}
    for i, (epoch, state) in enumerate(zip(_ckpt_epochs, _ckpt_states)):
        _m = SimpleMLP(input_dim=784, hidden_dim=128, output_dim=10)
        _m.load_state_dict(copy.deepcopy(state))
        _entk = compute_entk(_m, X_tensor, batch_size=100)
        _eigs = np.sort(np.linalg.eigvalsh(_entk))[::-1]
        entk_spectra[epoch] = _eigs

    # Plot with color gradient
    _fig, _ax = plt.subplots(figsize=(10, 6))

    _cmap = mpl.colormaps["plasma"]
    _n_spectra = len(entk_spectra)
    for i, (epoch, eigs) in enumerate(entk_spectra.items()):
        _color = _cmap(i / max(_n_spectra - 1, 1))
        _k = min(100, len(eigs))
        _pos = eigs[:_k][eigs[:_k] > 0]
        _label = f"Epoch {epoch}" if epoch > 0 else "Init"
        _ax.loglog(range(1, len(_pos) + 1), _pos, "o-",
                   markersize=2, color=_color, label=_label, alpha=0.85)

    _ax.set_xlabel("Eigenvalue index", fontsize=11)
    _ax.set_ylabel("Eigenvalue", fontsize=11)
    _ax.set_title("eNTK spectral evolution during training", fontsize=13)
    _ax.legend(fontsize=9)
    _ax.grid(True, alpha=0.3)
    _fig.tight_layout()

    mo.vstack([
        mo.md(
            "### eNTK evolution across training\n\n"
            "How does the eNTK spectrum change as the MLP trains?  "
            "Colors progress from init (dark) to fully trained (bright).\n\n"
            "In the lazy regime (large width), the eNTK stays nearly constant.  "
            "With a narrow 128-unit hidden layer, we're in the **feature learning regime** - "
            "the eNTK evolves significantly, reflecting representation learning."
        ),
        fig_to_image(_fig),
    ])
    return (entk_spectra,)


@app.cell(hide_code=True)
def spectral_decay_rates(
    mo, np, plt, fig_to_image,
    eigs_gram_all, eigs_entk_init, eigs_entk_trained, entk_spectra, COLORS,
):
    # Fit power-law decay: eigenvalue ~ k^(-alpha) in log-log
    # Use indices 2-50 to avoid edge effects
    _fit_range = slice(2, 50)
    _log_k = np.log(np.arange(1, 501)[_fit_range])

    def _fit_alpha(eigs, label):
        _pos = eigs[eigs > 0]
        if len(_pos) < 50:
            return None, label
        _log_e = np.log(_pos[_fit_range])
        _coeffs = np.polyfit(_log_k, _log_e, 1)
        return -_coeffs[0], label

    _results = []
    _alpha, _label = _fit_alpha(eigs_gram_all, "Gram (RBF)")
    if _alpha is not None:
        _results.append((_label, _alpha))

    _alpha, _label = _fit_alpha(eigs_entk_init, "eNTK (init)")
    if _alpha is not None:
        _results.append((_label, _alpha))

    _alpha, _label = _fit_alpha(eigs_entk_trained, "eNTK (trained)")
    if _alpha is not None:
        _results.append((_label, _alpha))

    # Build summary
    _lines = ["| Operator | Decay exponent (alpha) |", "|---|---|"]
    for _label, _alpha in _results:
        _lines.append(f"| {_label} | {_alpha:.3f} |")

    mo.md(
        "### Spectral decay rates\n\n"
        "Power-law fit $\\lambda_k \\sim k^{-\\alpha}$ over indices 3-50:\n\n"
        + "\n".join(_lines)
        + "\n\n"
        "Higher alpha means faster spectral decay (lower effective dimensionality).  "
        "Training typically increases alpha as the network concentrates on fewer "
        "task-relevant directions."
    )


if __name__ == "__main__":
    app.run()
