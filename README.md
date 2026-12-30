# Non-exchangeable fiber quantum unique ergodicity, fiber eigenstate thermalization, individual-eigenvector Gaussian waves, and bulk Sine_1 universality for random N-lifts of general base graphs

Paper: [main.pdf](manuscript/main.pdf)

Zenodo: [doi:10.5281/zenodo.25598500](https://doi.org/10.5281/zenodo.25598500) (all versions).

For a uniform random N-lift G of a fixed finite connected simple base graph H with minimum degree at least 3 (regular or non-regular, bipartite or non-bipartite), the ensemble symmetry group S_N^{|V_H|} preserves every vertex fiber individually, so fiber masses and lifted-edge inner products are ensemble invariants rather than uniform constants. Do non-regular random lifts still satisfy quantitative quantum unique ergodicity, eigenstate thermalization, individual-eigenvector Gaussian-wave convergence on arbitrary balls of the universal cover, and GOE bulk local eigenvalue universality?

Conditional on three unrefereed 2026 preprints (Huang-Xu, He-Huang-Wang, and Bourgade-Huang), this paper proves four results in the regular bulk spectrum S of the universal cover of H:

1. Quantitative non-uniform Fiber Quantum Unique Ergodicity for every new bulk eigenvector (away from zero energy if H is bipartite), with explicit density weights given by the universal-cover local spectral density (Theorem 1.1).
2. Quantitative Fiber Eigenstate Thermalization for pairs of bulk eigenvectors away from an explicit closed algebraic resonance locus (Theorem 1.3).
3. Quantitative mixed fourth moments and individual-eigenvector W_2 Gaussian-wave limits on finite balls of arbitrary fixed radius in the universal cover, resolving the single-eigenvector non-regular covariance obstruction (Theorem 1.5).
4. Bulk Sine_1 (GOE) local eigenvalue universality for the new and, away from the base spectrum, full eigenvalue point process (Theorem 1.6).

Work done while in research partnership with Axia (BRAG Research Partnership).

## Contents

- `manuscript/main.pdf`: Compiled preprint (34 pages, including linked Table of Notation).
- `manuscript/main.tex`: LaTeX source.
- `figures/fig1_fiber_que.pdf`, `figures/fig2_sine1_switching.pdf`: Vector figures.
- `manuscript/make_figures.py`: Reproducible figure-generation script.
- `verify_random_lifts_que.py`: Companion numerical and symbolic sanity verification script (not used by the proofs).

## Reproduction

```bash
python verify_random_lifts_que.py
cd manuscript && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```
