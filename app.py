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

__generated_with = "0.20.2"
app = marimo.App(width="medium")

with app.setup(hide_code=True):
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
        center_gram,
        alpha_normalize,
        laplacian_unnormalized,
        laplacian_symmetric,
        laplacian_random_walk,
        diffusion_map,
        median_bandwidth,
        fit_powerlaw,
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


@app.cell(hide_code=True)
def title():
    mo.md(r"""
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
    """)
    return


@app.cell(hide_code=True)
def data_controls():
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


@app.cell(hide_code=True)
def load_data(n_per_class_slider):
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


@app.cell(hide_code=True)
def bandwidth_controls(X):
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


@app.cell(hide_code=True)
def compute_gram(X, sigma_slider):
    _sigma = sigma_slider.value
    K = gram_rbf(X, sigma=_sigma)
    K_centered = center_gram(K)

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
        mo.md(
            f"Gram matrix **K** shape: `{K.shape}`, sigma = {_sigma:.1f}\n\n"
            "Also computing **K_centered** = HKH (double-centered for kernel PCA eigenvalues)"
        ),
        fig_to_image(_fig),
    ])
    return (K, K_centered)


@app.cell(hide_code=True)
def laplacian_controls():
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


@app.cell(hide_code=True)
def compute_laplacians(K, laplacian_dropdown):
    # Standard Laplacians (alpha=0, density-dependent)
    L_unnorm = laplacian_unnormalized(K)
    L_sym = laplacian_symmetric(K)
    L_rw = laplacian_random_walk(K)

    # Alpha-normalized kernel (alpha=1, density-independent Laplace-Beltrami)
    K_alpha = alpha_normalize(K, alpha=1.0)
    L_rw_alpha = laplacian_random_walk(K_alpha)
    L_sym_alpha = laplacian_symmetric(K_alpha)

    _variant = laplacian_dropdown.value
    if _variant == "random_walk":
        L_selected = L_rw
    elif _variant == "symmetric":
        L_selected = L_sym
    else:
        L_selected = L_unnorm

    mo.md(
        f"Computed all three Laplacian variants from K.\n\n"
        f"Also computed **alpha-normalized** (alpha=1) Laplacians "
        f"for density-independent Laplace-Beltrami approximation.\n\n"
        f"Currently selected: **{_variant}** (shape `{L_selected.shape}`)"
    )
    return L_rw, L_rw_alpha, L_selected, L_sym, L_sym_alpha, L_unnorm


@app.cell(hide_code=True)
def spectral_comparison(K_centered, L_selected, laplacian_dropdown):

    # Eigendecompose centered Gram (descending) - removes mean, shows kernel PCA variances
    _eigs_K = np.linalg.eigvalsh(K_centered)
    eigs_gram = np.sort(_eigs_K)[::-1]

    # Eigendecompose selected Laplacian (ascending)
    _eigs_L = np.linalg.eigvalsh(L_selected)
    eigs_laplacian = np.sort(_eigs_L)

    # Power-law fit on Gram eigenvalues
    _pl = fit_powerlaw(eigs_gram)
    _alpha = _pl["alpha"]
    _C = _pl["C"]
    _r2 = _pl["r_squared"]
    _k_fit = np.arange(_pl["k_min"], _pl["k_max"] + 1)
    _lambda_fit = _pl["C"] * _k_fit.astype(float) ** (-_pl["alpha"])

    # Resolution scale for this dataset: k* ~ n^{1/alpha}
    _n = len(eigs_gram)
    _k_star = _n ** (1.0 / _alpha) if _alpha > 0 else _n

    # --- Plots ---
    _fig, _axes = plt.subplots(1, 3, figsize=(17, 5))

    # Left: Gram eigenvalues (log-log) with power-law fit
    _ax = _axes[0]
    _k_range = np.arange(1, min(500, len(eigs_gram)) + 1)
    _ax.loglog(_k_range, eigs_gram[:len(_k_range)], "o", markersize=2.5,
               color=COLORS["teal"], alpha=0.7, label="Gram eigenvalues")
    _ax.loglog(_k_fit, _lambda_fit, "-", color=COLORS["coral"], linewidth=2,
               label=f"$\\lambda_k = {_C:.0f} \\cdot k^{{-{_alpha:.2f}}}$")
    # Mark resolution scale
    _ax.axvline(_k_star, color=COLORS["yellow"], linestyle="--", linewidth=1.2,
                alpha=0.8, label=f"$k^* = n^{{1/\\alpha}} \\approx {_k_star:.0f}$")
    _ax.set_xlabel("Rank k")
    _ax.set_ylabel("Eigenvalue")
    _ax.set_title("Centered Gram (HKH) + power-law fit")
    _ax.legend(fontsize=8)

    # Middle: Laplacian eigenvalues (linear scale - log is misleading near 1)
    _ax = _axes[1]
    _variant = laplacian_dropdown.value
    _n_show = min(200, len(eigs_laplacian))
    if _variant in ("random_walk", "symmetric"):
        # These have eigenvalues in [0, ~2], linear scale is better
        _ax.plot(range(_n_show), eigs_laplacian[:_n_show], "o-",
                 markersize=2, color=COLORS["coral"])
        _ax.set_ylabel("Eigenvalue")
    else:
        # Unnormalized can be large, use log
        _ax.semilogy(range(_n_show), eigs_laplacian[:_n_show], "o-",
                     markersize=2, color=COLORS["coral"])
        _ax.set_ylabel("Eigenvalue (log)")
    _ax.set_xlabel("Index (ascending)")
    _ax.set_title(f"Laplacian ({_variant}) eigenvalues")

    # Right: Gram vs Laplacian scatter (log-log for Gram axis)
    _ax = _axes[2]
    _n_sc = min(len(eigs_gram), len(eigs_laplacian), 500)
    # For random walk: Laplacian eig ≈ 1 - Markov eig, and Markov eig ∝ Gram eig / degree
    _ax.scatter(eigs_gram[:_n_sc], eigs_laplacian[:_n_sc], s=8, alpha=0.5,
                color=COLORS["yellow"])
    _ax.set_xscale("log")
    _ax.set_xlabel("Gram eigenvalue (log)")
    _ax.set_ylabel("Laplacian eigenvalue")
    _ax.set_title("Gram vs Laplacian (rank-paired)")

    _fig.tight_layout()

    # Scaling law predictions
    _beta_res = _pl["beta_resolution"]
    _beta_src = _pl["beta_source_s1"]

    mo.vstack([
        mo.md(
            "### Spectral comparison: centered Gram vs Laplacian\n\n"
            f"**Power-law fit** (centered Gram $HKH$): $\\lambda_k = {_C:.0f} \\cdot k^{{-{_alpha:.2f}}}$ "
            f"over ranks [{_pl['k_min']}, {_pl['k_max']}], $R^2 = {_r2:.4f}$\n\n"
            f"**Scaling law predictions** (Maloney-Roberts-Sully 2022):\n"
            f"- Resolution-limited: $\\beta = (\\alpha-1)/\\alpha = {_beta_res:.3f}$, "
            f"so $L(n) \\sim n^{{-{_beta_res:.3f}}}$\n"
            f"- Source condition $s=1$: $\\beta = \\alpha/(\\alpha+1) = {_beta_src:.3f}$\n"
            f"- Resolution scale: $k^* = n^{{1/\\alpha}} \\approx {_k_star:.0f}$ "
            f"modes resolved from $n = {_n}$ points"
        ),
        fig_to_image(_fig),
    ])
    return eigs_gram, eigs_laplacian


@app.cell(hide_code=True)
def spectral_verification(K):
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
    return


@app.cell(hide_code=True)
def diffusion_controls():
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


@app.cell(hide_code=True)
def diffusion_embedding(K, dim_slider, t_slider, y):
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
    return


@app.cell(hide_code=True)
def eigenvector_images(K, X):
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
    return


@app.cell(hide_code=True)
def spectral_decay(K_centered, L_rw_alpha, L_sym_alpha):

    # Centered Gram eigenvalues (descending) - kernel PCA variances
    _eigs_K = np.sort(np.linalg.eigvalsh(K_centered))[::-1]

    # Alpha-normalized (alpha=1) Laplacian -> kernel-space: mu = 1 - lambda
    # This gives density-independent Laplace-Beltrami eigenvalues
    _eigs_Lr = np.sort(np.linalg.eigvalsh(L_rw_alpha))
    _markov = (1.0 - _eigs_Lr)[::-1]  # descending

    _eigs_Ls = np.sort(np.linalg.eigvalsh(L_sym_alpha))
    _normed = (1.0 - _eigs_Ls)[::-1]  # descending

    # Skip trivial eigenvalue (index 0)
    _spectra = {
        "Centered Gram ($HKH$)": _eigs_K[_eigs_K > 0],  # skip negative/zero
        "Markov $\\alpha$=1 ($1 - \\lambda_{rw}$)": _markov[1:],
        "Normalized $\\alpha$=1 ($1 - \\lambda_{sym}$)": _normed[1:],
    }

    _max_k = 200
    _colors_list = [COLORS["teal"], COLORS["coral"], COLORS["yellow"]]
    _fig, _ax = plt.subplots(figsize=(10, 6))
    _fit_info = []

    for _i, (_name, _eigs) in enumerate(_spectra.items()):
        _k = min(_max_k, len(_eigs))
        _pos = _eigs[:_k]
        _pos = _pos[_pos > 0]
        _ks = np.arange(1, len(_pos) + 1)
        _ax.loglog(_ks, _pos, "o", markersize=2.5, label=_name,
                   color=_colors_list[_i % len(_colors_list)], alpha=0.7)

        # Power-law fit
        _pl = fit_powerlaw(_pos)
        _k_fit = np.arange(_pl["k_min"], _pl["k_max"] + 1)
        _lambda_fit = _pl["C"] * _k_fit.astype(float) ** (-_pl["alpha"])
        _ax.loglog(_k_fit, _lambda_fit, "-",
                   color=_colors_list[_i % len(_colors_list)], linewidth=1.5, alpha=0.9)
        _fit_info.append(f"- **{_name}**: $\\alpha = {_pl['alpha']:.2f}$, "
                         f"$R^2 = {_pl['r_squared']:.3f}$")

    _ax.set_xlabel("Rank k (excluding trivial eigenvalue)")
    _ax.set_ylabel("Eigenvalue")
    _ax.legend(fontsize=9)
    _ax.set_title("Spectral decay: Gram vs Markov vs normalized kernel")
    _fig.tight_layout()

    mo.vstack([
        mo.md(
            "### Spectral decay comparison (log-log)\n\n"
            "Comparing eigenvalue decay in **kernel space** with proper normalizations:\n"
            "- **Gram**: double-centered ($HKH$) so eigenvalues = kernel PCA variances\n"
            "- **Laplacians**: alpha-normalized ($\\alpha=1$, Coifman-Lafon) for "
            "density-independent Laplace-Beltrami approximation, "
            "then $1 - \\lambda_L$ to convert to kernel eigenvalues\n\n"
            "**Power-law fits** $\\mu_k \\sim C \\cdot k^{-\\alpha}$:\n"
            + "\n".join(_fit_info)
        ),
        fig_to_image(_fig),
    ])
    return


if __name__ == "__main__":
    app.run()
