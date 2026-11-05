# Invariant multi-marginal optimal transport

Python implementation of a numerical illustration for multi-marginal optimal transport with rotational alignment. The experiment compares a classical model with an invariant model for three two-dimensional terminal marginals. The initial joint measure is a discrete Dirac mass; only the terminal marginals are prescribed. The first angle is fixed, while the other two are updated between fixed-angle primal–dual blocks.

The implementation uses a six-dimensional staggered grid, auxiliary collocated variables, an H1 continuity-dual update, and angle derivatives of both the action and continuity terms. Reported actions and constraint residuals are finite-iteration diagnostics, not certified optimal values.

## Installation

From the project root, create an environment and install the packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib pytest
```

The source archive was developed using Python 3.13; exact package versions for the paper run are not recorded. An environment with Python 3.13 is a reasonable starting point.

## Run the comparison

```bash
python -m scripts.test_outer_convergence
```

The settings in the `if __name__ == "__main__"` block currently specify `grid_size=7`, `Nt=8`, three inner iterations per outer block, and 150 outer iterations (450 PDHG steps for each method). The script writes plots, marginal paths, histories, configuration, and summaries to `figures/outer_comparison_contour/`. **Running it overwrites files in that output folder.** To preserve existing results, change `output_dir` in the script or call `main` with another directory.

For a small smoke run, which checks execution rather than numerical accuracy:

```bash
MPLBACKEND=Agg python -c 'from scripts.test_outer_convergence import main; main(grid_size=3, Nt=2, inner_iterations=1, outer_iterations=1, output_dir="figures/smoke_run", show=False, verbose=False)'
```

The full grid `7^6` is computationally expensive. The attached 450-step summary reports roughly 53–57 minutes per method on its original machine; times vary by hardware and software.

To inspect saved marginal masses and second moments:

```bash
python -m scripts.check_marginal_moments
```

Check the input directory in that script before use.

## Tests

```bash
python -m pytest -q
```

## Result provenance

The supplied `figures/outer_comparison_contour/summary.json` contains the 450-step results discussed in the manuscript. Its `configuration.json`, however, specifies 15 outer iterations and step sizes of 0.7; the current script specifies 150 outer iterations and step sizes of 0.6. Therefore the configuration file cannot be treated as a verified record of those results. Some plots may have been generated separately or overwritten; in particular, the continuity plot was identified as an older plot. Preserve the supplied files and verify the original run settings and all figure histories before making a numerical reproducibility claim.

The terminal marginals are constructed by functions in `invariant_mmot/benchmarks.py` and the comparison script. Inspect the exact code version and parameter values when documenting the experiment.

## Project layout

- `invariant_mmot/`: operators, objectives, solvers, diagnostics, and benchmark definitions.
- `scripts/`: comparison, fixed-angle experiment, and marginal-moment inspection.
- `tests/`: numerical and operator tests.
- `figures/`: supplied experiment outputs, including historical runs; filenames alone do not establish common provenance.

## Citation

The associated paper is in preparation. Add a bibliographic citation or DOI when available.
