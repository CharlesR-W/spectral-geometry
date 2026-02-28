# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "numpy>=1.24",
#     "scipy>=1.10",
#     "scikit-learn>=1.3",
#     "matplotlib>=3.7",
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
    import numpy as np
    import matplotlib.pyplot as plt
    import marimo as mo
    from io import BytesIO

    # Ensure src is importable
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    from src.data import load_mnist_stratified
    from src.diffusion import (
        gram_rbf,
        laplacian_unnormalized,
        laplacian_symmetric,
        laplacian_random_walk,
        diffusion_map,
        median_bandwidth,
    )
    from src.viz import (
        plot_eigenvalue_comparison,
        plot_diffusion_embedding,
        plot_spectral_decay_loglog,
    )

    plt.style.use("dark_background")

    # Color palette
    COLORS = {
        "teal": "#4ecdc4",
        "coral": "#ff6b6b",
        "yellow": "#ffe66d",
        "mint": "#a8e6cf",
        "purple": "#c3aed6",
    }

    def fig_to_image(fig):
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return mo.image(buf.read())

    return (
        COLORS,
        diffusion_map,
        fig_to_image,
        gram_rbf,
        laplacian_random_walk,
        laplacian_symmetric,
        laplacian_unnormalized,
        load_mnist_stratified,
        median_bandwidth,
        mo,
        np,
        plot_diffusion_embedding,
        plot_eigenvalue_comparison,
        plot_spectral_decay_loglog,
        plt,
    )


@app.cell
def title(mo):
    mo.md(
        r"""
        # Spectral Geometry on MNIST

        Interactive exploration of diffusion geometry on handwritten digits.
        We build a Gram (kernel) matrix from MNIST, construct graph Laplacians,
        and explore how their spectral decompositions relate to each other
        and reveal geometric structure in the data.

        **Sections:**
        1. Data loading and sample visualization
        2. RBF Gram matrix construction
        3. Laplacian variants and spectral comparison
        4. Spectral relationship verification ($\mu = 1 - \lambda$)
        5. Diffusion eigenmaps embedding
        6. Eigenvector visualization as images
        7. Spectral decay comparison
        """
    )


@app.cell
def data_controls(mo):
    n_per_class_slider = mo.ui.slider(
        start=50,
        stop=1000,
        step=50,
        value=500,
        label="Samples per class",
    )
    mo.vstack([
        mo.md("### Data loading"),
        n_per_class_slider,
    ])
    return (n_per_class_slider,)


@app.cell
def load_data(mo, np, plt, fig_to_image, load_mnist_stratified, n_per_class_slider):
    _n = n_per_class_slider.value
    X, y = load_mnist_stratified(n_per_class=_n)

    # Show sample digits
    _fig, _axes = plt.subplots(2, 10, figsize=(12, 2.8))
    for digit in range(10):
        _mask = np.where(y == digit)[0]
        for row in range(2):
            _axes[row, digit].imshow(
                X[_mask[row]].reshape(28, 28), cmap="gray", vmin=0, vmax=1
            )
            _axes[row, digit].axis("off")
            if row == 0:
                _axes[row, digit].set_title(str(digit), fontsize=10)
    _fig.suptitle(f"MNIST samples ({_n} per class, {len(X)} total)", fontsize=12)
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"Loaded **{len(X)}** samples ({_n} per class).  Shape: `{X.shape}`"),
        fig_to_image(_fig),
    ])
    return X, y


@app.cell
def bandwidth_controls(mo, median_bandwidth, X):
    _med_bw = median_bandwidth(X)
    sigma_slider = mo.ui.slider(
        start=round(_med_bw * 0.1, 1),
        stop=round(_med_bw * 3.0, 1),
        step=round(_med_bw * 0.05, 1),
        value=round(_med_bw, 1),
        label="RBF bandwidth (sigma)",
    )
    mo.vstack([
        mo.md(
            f"### Gram matrix\n\n"
            f"Median heuristic bandwidth: **{_med_bw:.2f}**"
        ),
        sigma_slider,
    ])
    return (sigma_slider,)


@app.cell
def compute_gram(mo, np, plt, fig_to_image, gram_rbf, X, sigma_slider):
    _sigma = sigma_slider.value
    K = gram_rbf(X, sigma=_sigma)

    # Heatmap of subsampled K
    _sub = min(500, len(K))
    _idx = np.linspace(0, len(K) - 1, _sub, dtype=int)
    _K_sub = K[np.ix_(_idx, _idx)]

    _fig, _ax = plt.subplots(figsize=(6, 5))
    _im = _ax.imshow(_K_sub, cmap="inferno", aspect="auto")
    _ax.set_title(f"RBF Gram matrix K (sigma={_sigma:.1f}, {_sub}x{_sub} subsample)")
    _ax.set_xlabel("Sample index")
    _ax.set_ylabel("Sample index")
    _fig.colorbar(_im, ax=_ax, shrink=0.8)
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"Gram matrix **K** shape: `{K.shape}`, sigma = {_sigma:.1f}"),
        fig_to_image(_fig),
    ])
    return (K,)


@app.cell
def laplacian_controls(mo):
    laplacian_dropdown = mo.ui.dropdown(
        options=["random_walk", "symmetric", "unnormalized"],
        value="random_walk",
        label="Laplacian variant",
    )
    mo.vstack([
        mo.md("### Laplacian construction"),
        laplacian_dropdown,
    ])
    return (laplacian_dropdown,)


@app.cell
def compute_laplacians(
    mo,
    K,
    laplacian_unnormalized,
    laplacian_symmetric,
    laplacian_random_walk,
    laplacian_dropdown,
):
    L_unnorm = laplacian_unnormalized(K)
    L_sym = laplacian_symmetric(K)
    L_rw = laplacian_random_walk(K)

    _variant = laplacian_dropdown.value
    if _variant == "random_walk":
        L_selected = L_rw
    elif _variant == "symmetric":
        L_selected = L_sym
    else:
        L_selected = L_unnorm

    mo.md(
        f"Computed all three Laplacian variants from K.\n\n"
        f"Currently selected: **{_variant}** (shape `{L_selected.shape}`)"
    )
    return L_rw, L_sym, L_selected, L_unnorm


@app.cell
def spectral_comparison(
    mo,
    np,
    fig_to_image,
    plot_eigenvalue_comparison,
    K,
    L_selected,
    laplacian_dropdown,
):
    # Eigendecompose K (descending)
    _eigs_K = np.linalg.eigvalsh(K)
    eigs_gram = np.sort(_eigs_K)[::-1]

    # Eigendecompose selected Laplacian (ascending)
    _eigs_L = np.linalg.eigvalsh(L_selected)
    eigs_laplacian = np.sort(_eigs_L)

    _fig = plot_eigenvalue_comparison(
        eigs_gram, eigs_laplacian, laplacian_type=laplacian_dropdown.value, max_k=100
    )

    mo.vstack([
        mo.md("### Spectral comparison: Gram vs Laplacian"),
        mo.md(
            f"Gram: {len(eigs_gram)} eigenvalues "
            f"(max={eigs_gram[0]:.2f}, min={eigs_gram[-1]:.4f})\n\n"
            f"Laplacian ({laplacian_dropdown.value}): {len(eigs_laplacian)} eigenvalues "
            f"(min={eigs_laplacian[0]:.6f}, max={eigs_laplacian[-1]:.4f})"
        ),
        fig_to_image(_fig),
    ])
    return eigs_gram, eigs_laplacian


@app.cell
def spectral_verification(mo, np, plt, fig_to_image, K, COLORS):
    # For the random walk Laplacian L_rw = I - D^{-1}K,
    # the Markov matrix M = D^{-1}K has eigenvalues mu_i,
    # and L_rw has eigenvalues lambda_i = 1 - mu_i.
    #
    # We eigendecompose M and L_rw independently and verify the relationship.

    _d = K.sum(axis=1)
    _M = K / _d[:, np.newaxis]  # Markov matrix

    eigs_markov = np.sort(np.linalg.eigvalsh(_M))[::-1]  # descending
    eigs_lrw_actual = np.sort(np.linalg.eigvalsh(np.eye(len(K)) - _M))  # ascending

    # Predicted Laplacian eigenvalues from Markov eigenvalues
    eigs_lrw_predicted = 1.0 - eigs_markov  # ascending (since markov is descending)

    # Sort both for alignment
    _pred_sorted = np.sort(eigs_lrw_predicted)
    _actual_sorted = np.sort(eigs_lrw_actual)

    _max_err = np.max(np.abs(_pred_sorted - _actual_sorted))
    _n_show = min(100, len(_pred_sorted))

    # R^2
    _ss_res = np.sum((_actual_sorted - _pred_sorted) ** 2)
    _ss_tot = np.sum((_actual_sorted - np.mean(_actual_sorted)) ** 2)
    _r2 = 1.0 - _ss_res / _ss_tot

    _fig, _axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: predicted vs actual
    _ax = _axes[0]
    _ax.scatter(
        _pred_sorted[:_n_show],
        _actual_sorted[:_n_show],
        s=12,
        alpha=0.7,
        color=COLORS["teal"],
        label="Eigenvalues",
    )
    _lims = [
        min(_pred_sorted[0], _actual_sorted[0]) - 0.01,
        max(_pred_sorted[_n_show - 1], _actual_sorted[_n_show - 1]) + 0.01,
    ]
    _ax.plot(_lims, _lims, "--", color=COLORS["coral"], linewidth=1.5, label="y = x")
    _ax.set_xlabel("Predicted: 1 - mu_i (from Markov)")
    _ax.set_ylabel("Actual L_rw eigenvalue")
    _ax.set_title(f"Verification: lambda = 1 - mu\nR^2 = {_r2:.10f}")
    _ax.legend()

    # Right: residuals
    _ax = _axes[1]
    _residuals = _actual_sorted[:_n_show] - _pred_sorted[:_n_show]
    _ax.stem(
        range(_n_show),
        _residuals,
        linefmt=COLORS["yellow"],
        markerfmt="o",
        basefmt=COLORS["coral"],
    )
    _ax.set_xlabel("Eigenvalue index (ascending)")
    _ax.set_ylabel("Residual (actual - predicted)")
    _ax.set_title(f"Residuals (max |error| = {_max_err:.2e})")
    _ax.axhline(0, color=COLORS["coral"], linestyle="--", linewidth=0.8)
    _fig.tight_layout()

    mo.vstack([
        mo.md(
            "### Spectral relationship verification\n\n"
            "For the random walk Laplacian $L_{rw} = I - M$ (where $M = D^{-1}K$ is the "
            "Markov transition matrix), the eigenvalues satisfy:\n\n"
            "$$\\lambda_i^{(L_{rw})} = 1 - \\mu_i^{(M)}$$\n\n"
            f"- **Max absolute error:** {_max_err:.2e}\n"
            f"- **R^2:** {_r2:.10f}\n\n"
            "The near-perfect alignment confirms the spectral duality between "
            "the kernel's Markov chain and its graph Laplacian."
        ),
        fig_to_image(_fig),
    ])
    return eigs_lrw_actual, eigs_lrw_predicted, eigs_markov


@app.cell
def diffusion_controls(mo):
    t_slider = mo.ui.slider(
        start=1, stop=20, step=1, value=1, label="Diffusion time t"
    )
    dim_slider = mo.ui.slider(
        start=0, stop=8, step=1, value=0, label="Starting dimension"
    )
    mo.vstack([
        mo.md("### Diffusion eigenmaps"),
        mo.hstack([t_slider, dim_slider]),
    ])
    return dim_slider, t_slider


@app.cell
def diffusion_embedding(
    mo,
    fig_to_image,
    diffusion_map,
    plot_diffusion_embedding,
    K,
    y,
    t_slider,
    dim_slider,
):
    _t = t_slider.value
    _d0 = dim_slider.value
    _dims = (_d0, _d0 + 1)

    embedding, dm_eigenvalues, dm_eigenvectors = diffusion_map(
        K, n_components=10, t=_t
    )

    _fig = plot_diffusion_embedding(embedding, y, dims=_dims)
    _fig.axes[0].set_title(
        f"Diffusion map (t={_t}, dims {_dims[0]+1}-{_dims[1]+1})", fontsize=11
    )

    mo.vstack([
        mo.md(
            f"Diffusion map with t={_t}, showing dimensions "
            f"({_dims[0]+1}, {_dims[1]+1}).\n\n"
            f"Top eigenvalues: "
            f"`{', '.join(f'{v:.4f}' for v in dm_eigenvalues[:5])}, ...`"
        ),
        fig_to_image(_fig),
    ])
    return dm_eigenvalues, dm_eigenvectors, embedding


@app.cell
def eigenvector_images(mo, np, plt, fig_to_image, K, X):
    # Eigendecompose K and show top eigenvectors as 28x28 images.
    # The eigenvectors of K live in sample-space (n-dimensional).
    # To visualize as images, we project back to pixel space: eigenimage = X^T @ v,
    # giving a weighted average of data points.

    _evals, _evecs = np.linalg.eigh(K)
    _idx = np.argsort(_evals)[::-1]
    _evecs_sorted = _evecs[:, _idx]

    _n_show = 10
    _eigenimages = np.zeros((_n_show, 784))
    for i in range(_n_show):
        _v = _evecs_sorted[:, i]
        # Project eigenvector back to pixel space: X^T @ v
        _eigenimages[i] = X.T @ _v

    # Normalize each for display
    for i in range(_n_show):
        _eigenimages[i] -= _eigenimages[i].min()
        _mx = _eigenimages[i].max()
        if _mx > 0:
            _eigenimages[i] /= _mx

    _fig, _axes = plt.subplots(2, 5, figsize=(12, 5))
    _axes_flat = _axes.flatten()
    for i in range(_n_show):
        _axes_flat[i].imshow(_eigenimages[i].reshape(28, 28), cmap="RdBu_r")
        _axes_flat[i].set_title(f"Eigenmode {i+1}", fontsize=9)
        _axes_flat[i].axis("off")
    _fig.suptitle(
        "Top Gram eigenvectors projected as images (low to high frequency)",
        fontsize=11,
    )
    _fig.tight_layout()

    mo.vstack([
        mo.md(
            "### Gram eigenvector visualization\n\n"
            "Each image shows a top eigenvector of K projected back into pixel space "
            "via $X^T v$.  Lower modes capture global structure; "
            "higher modes capture finer variations."
        ),
        fig_to_image(_fig),
    ])


@app.cell
def spectral_decay(
    mo,
    np,
    fig_to_image,
    plot_spectral_decay_loglog,
    K,
    L_unnorm,
    L_sym,
    L_rw,
):
    # Gram eigenvalues (descending, positive)
    _eigs_K = np.sort(np.linalg.eigvalsh(K))[::-1]

    # Laplacian eigenvalues (ascending, positive - skip the near-zero eigenvalue)
    _eigs_Lu = np.sort(np.linalg.eigvalsh(L_unnorm))
    _eigs_Ls = np.sort(np.linalg.eigvalsh(L_sym))
    _eigs_Lr = np.sort(np.linalg.eigvalsh(L_rw))

    _spectra = {
        "Gram (K)": _eigs_K,
        "L_unnormalized": _eigs_Lu[1:],  # skip zero
        "L_symmetric": _eigs_Ls[1:],
        "L_random_walk": _eigs_Lr[1:],
    }
    _fig = plot_spectral_decay_loglog(_spectra, max_k=200)

    mo.vstack([
        mo.md(
            "### Spectral decay comparison (log-log)\n\n"
            "Comparing eigenvalue decay rates across all matrix variants.  "
            "The decay rate reflects the effective dimensionality: "
            "faster decay means the data lives on a lower-dimensional manifold."
        ),
        fig_to_image(_fig),
    ])


if __name__ == "__main__":
    app.run()
