# Spectral Geometry on MNIST

Exploring the spectral relationships between three fundamental matrix operators on data:

1. **Gram matrix** (kernel matrix K) - encodes pairwise similarity
2. **Graph Laplacian** (L) - encodes manifold geometry via random walks
3. **Empirical Neural Tangent Kernel** (eNTK) - encodes what a neural network "sees"

These three objects share deep connections: under idealized conditions they share the same eigenfunctions (Laplace-Beltrami eigenfunctions on the data manifold), differing only in how eigenvalues are transformed.  This project makes those connections concrete and visual on MNIST.

## Key Questions

- How do Gram and Laplacian eigenvalues relate?  (Verify: mu_i = 1 - lambda_i for random walk Laplacian)
- How does eigenvalue decay compare across all three operators?  (Log-log scaling laws)
- Does the eNTK at initialization resemble the data kernel?  Does training change this alignment?
- What do the eigenvectors look like as images?  (Low-frequency = global structure, high-frequency = local texture)

## Running

```bash
# Install dependencies
cd spectral-geometry
uv sync              # Phase 1-2 (diffusion geometry + wavelets)
uv sync --extra gpu  # Phase 3 (eNTK, requires PyTorch)
uv sync --extra dev  # Development (pytest, ruff)

# Phase 1-2: Diffusion geometry + graph wavelets
marimo edit app.py

# Phase 3: eNTK three-way spectral comparison
marimo edit app_entk.py

# Tests
uv run pytest tests/ -v
```

## Project Structure

```
spectral-geometry/
├── app.py              # Phase 1-2: diffusion eigenmaps + wavelets on MNIST
├── app_entk.py         # Phase 3: Gram vs Laplacian vs eNTK comparison
├── pyproject.toml
├── src/
│   ├── data.py         # MNIST stratified subsampling
│   ├── diffusion.py    # Gram matrix, 3 Laplacian variants, diffusion maps
│   ├── wavelets.py     # Graph wavelets via PyGSP heat kernels
│   ├── entk.py         # eNTK via torch.func, MLP training
│   └── viz.py          # Spectral visualization helpers
└── tests/
    ├── test_data.py
    ├── test_diffusion.py
    ├── test_wavelets.py
    └── test_entk.py
```

## References

- Coifman & Lafon, "Diffusion Maps," ACHA (2006)
- Smola & Kondor, "Kernels and Regularization on Graphs," COLT (2003)
- Bordelon, Canatar & Pehlevan, "Spectrum Dependent Learning Curves," ICML (2020)
- Lin, "Feature Identification via the Empirical NTK," arXiv:2510.00468 (2025)
- Kumar et al., "Grokking as Lazy to Rich Transition," ICLR (2024)
- Hammond, Vandergheynst & Gribonval, "Wavelets on Graphs," ACHA (2011)

---

Written with Claude.
