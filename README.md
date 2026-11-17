# Rotationally invariant multi-marginal transport: numerical illustration

This repository contains the solver and saved results for a finite-budget comparison of classical and rotationally invariant dynamic multi-marginal optimal transport. The example has three two-dimensional terminal marginals supported in the unit disk. The initial joint measure is a Dirac mass at the origin, and only the terminal marginals are prescribed; the terminal joint coupling is left free.

The invariant computation fixes the first angle as a gauge and updates the other two angles between fixed-angle primal-dual blocks. The numerical example illustrates the method. It does not establish convergence of the discretization or certify an optimal value.

## Saved benchmark

The selected run is in `figures/article_disk_illustration/`. It uses a `7 × 7` spatial grid for each marginal, `Nt = 8`, three inner PDHG steps per outer block, and 500 outer blocks. Thus each method receives 1,500 inner PDHG steps. Both methods use the same discretized input marginals and iteration budget.

The recorded settings are in `configuration.json`. They include `tau_rho = tau_m = tau_phi = 0.2`, `tau_E = 0.9`, density floor `1e-8`, input angles `(0°, 30°, −35°)`, and quadrature order 8. The marginal densities are cell-averaged and normalized separately; rotations on the Cartesian grid are approximate.

At the saved final iterates, the reported auxiliary action is `0.0270248` for the classical method and `0.0255613` for the invariant method. The continuity residuals are `0.08646` and `0.09226`, respectively; the terminal marginal residuals are `0.001219` and `0.001062`. These are finite-iteration diagnostics. In particular, the lower recorded action for the invariant run does not by itself show that its converged optimum is lower.

The folder also contains the per-method histories, terminal joint arrays, conditional means, input plot, settings, and summary. These are the saved outputs used to generate the article figures; the figure-generation script does not rerun the solver.

## Generate the article figures

From the project root, run:

```bash
python -m scripts.generate_article_figures
```

The script reads the saved files in `figures/article_disk_illustration/` and writes five PNGs to `figures/paper_figures/`:

- `01_input_marginals.png`
- `02_angle_evolution.png`
- `03_action_full_and_zoom_after_300.png`
- `04_conditional_mean_1_to_2.png`
- `04_conditional_mean_1_to_3.png`

The action figure shows both methods on shared axes, with a full-run view and a close-up from iteration 300 onward. The map figures show the conditional-mean displacements for `$X_1 \to X_2$` and `$X_1 \to X_3$`. The invariant conditional means are rotated back to physical coordinates before comparison. The target translation by `(1.5, 1.5)` is for display only and does not change the solver data.

The conditional mean is estimated from the saved finite-grid terminal joint density and interpolated for display. In general, a conditional mean need not be a deterministic Monge map: it averages the possible destinations conditioned on the source point. The arrows therefore show the displacement of that conditional average, not individual transport paths. The figures should be described as visualizations of the finite-grid estimator, not as continuous optimal maps.

The input marginal image is copied from the saved solver output. For the contour overlays, the generator calls the same marginal function and normalization routine used by the solver through `scripts/plot_gaussian_marginals.py`.

To choose different folders, pass `--data-dir` and `--output-dir`:

```bash
python -m scripts.generate_article_figures \
  --data-dir figures/article_disk_illustration \
  --output-dir figures/paper_figures
```

## Run the benchmark again

The solver benchmark is computationally expensive and overwrites files in `figures/article_disk_illustration/`. Run it only when a new solve is intended:

```bash
python -m scripts.test_outer_gaussian
```

Regenerating the figures with `scripts.generate_article_figures` uses the saved results and does not start this solve.

## Environment

The project was developed with Python 3.13. Exact package versions from the saved benchmark environment were not recorded. Install the plotting and numerical dependencies with:

```bash
python -m pip install numpy matplotlib pandas scipy pytest
```

Run the test suite from the project root with:

```bash
python -m pytest -q
```

## Project layout

- `invariant_mmot/` — solver, discretization, geometry, and diagnostics.
- `scripts/test_outer_gaussian.py` — disk-supported classical/invariant benchmark.
- `scripts/generate_article_figures.py` — figure generation from saved run outputs.
- `scripts/plot_gaussian_marginals.py` — shared marginal definition and discretization helper.
- `tests/` — operator and solver tests.
- `figures/article_disk_illustration/` — saved benchmark outputs and provenance.
- `figures/paper_figures/` — generated article figures.

For the mathematical formulation and claims, refer to the associated manuscript.
