"""Fixed-angle MMOT experiment with live progress printing."""

from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt

from invariant_mmot.benchmarks import make_three_marginals
from invariant_mmot.inner_solver import solve_inner
from invariant_mmot.dual import continuity_dual_update
from invariant_mmot.marginals import marginalize_terminal_density


STATE_KEYS = (
    "rho",
    "momentum",
    "phi",
    "phi_previous",
    "psis",
    "psis_previous",
    "r",
    "z",
    "eta",
    "eta_previous",
    "xi",
    "xi_previous",
)

# Only these scalar quantities are saved and presented.
HISTORY_KEYS = (
    "iteration",
    "action",
    "continuity_norm",
    "marginal_norm",
    "density_link_norm",
    "momentum_link_norm",
)


# ============================================================
# INITIALIZATION
# ============================================================


def make_discrete_delta_origin(grid_size, h):
    if grid_size < 3 or grid_size % 2 == 0 or h <= 0:
        raise ValueError(
            "Use an odd grid_size >= 3 and h > 0."
        )

    rho0 = np.zeros((grid_size,) * 6)
    rho0[(grid_size // 2,) * 6] = h**-6

    return rho0


def make_terminal_product_density(targets):
    """Initial coupling only; it is not prescribed by the solver."""
    mu1, mu2, mu3 = targets

    return (
        mu1[:, :, None, None, None, None]
        * mu2[None, None, :, :, None, None]
        * mu3[None, None, None, None, :, :]
    )


def make_linear_initial_path(rho0, terminal, Nt):
    return np.stack(
        [
            (1.0 - k / Nt) * rho0
            + (k / Nt) * terminal
            for k in range(Nt + 1)
        ]
    )


def make_zero_momentum(Nt, cell_shape):
    momentum = []

    for axis in range(6):
        shape = list(cell_shape)
        shape[axis] -= 1

        momentum.append(
            np.zeros((Nt,) + tuple(shape))
        )

    return momentum


# ============================================================
# FIXED-BUDGET SOLVE WITH LIVE PRINTING
# ============================================================


def run_inner_with_progress(
    solver_arguments,
    inner_iterations,
    verbose=True,
    print_every=10,
):
    """
    Execute exactly inner_iterations steps.

    Splitting into printing blocks preserves every current and
    previous dual variable, so print_every does not change the
    mathematical iteration.

    Only scalar histories are accumulated.
    """
    for name, value in (
        ("inner_iterations", inner_iterations),
        ("print_every", print_every),
    ):
        if (
            not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    arguments = dict(solver_arguments)

    history = {
        key: []
        for key in HISTORY_KEYS
    }

    completed = 0
    failed_cg_solves = 0

    if verbose:
        print(
            "\n iter |    action    | continuity | "
            "marginals  | density link | momentum link",
            flush=True,
        )

    while completed < inner_iterations:
        # Print iteration 1, then multiples of print_every,
        # and finally the prescribed last iteration.
        if not verbose:
            block_size = inner_iterations - completed
        elif completed == 0:
            block_size = 1
        else:
            next_print = (
                (completed // print_every + 1)
                * print_every
            )

            block_size = min(
                next_print - completed,
                inner_iterations - completed,
            )

        result, block_history = solve_inner(
            **arguments,
            inner_iterations=block_size,
        )

        history["iteration"].extend(
            completed + int(i)
            for i in block_history["iteration"]
        )

        # The objective of the split PDHG formulation.
        history["action"].extend(
            float(value)
            for value in block_history["auxiliary_action"]
        )

        for key in HISTORY_KEYS[2:]:
            history[key].extend(
                float(value)
                for value in block_history[key]
            )

        failed_cg_solves += sum(
            not value
            for value in block_history["cg_converged"]
        )

        completed += block_size

        if verbose:
            print(
                f"{completed:5d} | "
                f"{history['action'][-1]:.6e} | "
                f"{history['continuity_norm'][-1]:.3e} | "
                f"{history['marginal_norm'][-1]:.3e} | "
                f"{history['density_link_norm'][-1]:.3e} | "
                f"{history['momentum_link_norm'][-1]:.3e}",
                flush=True,
            )

        # Exact continuation: preserve the entire split state.
        for key in STATE_KEYS:
            arguments[key + "_initial"] = result[key]

    result = dict(result)

    result["iterations"] = completed
    result["pdhg_action"] = history["action"][-1]
    result["unconverged_cg_solves"] = failed_cg_solves

    return result, history


# ============================================================
# PLOTS
# ============================================================


def plot_results(
    result,
    history,
    targets,
    coordinates,
    h,
    dt,
):
    figures = {}
    iterations = np.asarray(history["iteration"])

    # --------------------------------------------------------
    # Split PDHG objective
    # --------------------------------------------------------

    action = np.asarray(
        history["action"],
        dtype=float,
    )

    if not np.all(np.isfinite(action)):
        raise RuntimeError(
            "The split PDHG action contains nonfinite values. "
            "Inspect the run before plotting its objective."
        )

    fig, ax = plt.subplots(
        figsize=(7, 4),
        layout="constrained",
    )

    ax.plot(
        iterations,
        action,
        color="tab:blue",
    )

    ax.set(
        xlabel="PDHG iteration",
        ylabel=r"$\mathcal{J}_{\theta}(r^j,z^j)$",
        title="Barycentric action at the PDHG iterate",
    )

    ax.grid(True, alpha=0.25)

    figures["pdhg_action"] = fig

    # --------------------------------------------------------
    # Feasibility
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(8, 5),
        layout="constrained",
    )

    for key, label in (
        ("continuity_norm", "Continuity"),
        ("marginal_norm", "Terminal marginals"),
        ("density_link_norm", r"$r-M_t\rho$"),
        ("momentum_link_norm", r"$z-C_hm$"),
    ):
        values = np.asarray(
            history[key],
            dtype=float,
        )

        if not np.all(np.isfinite(values)):
            raise RuntimeError(
                f"Nonfinite constraint residual: {key}."
            )

        # Exact zeros have no finite logarithm.
        ax.plot(
            iterations,
            np.where(values > 0.0, values, np.nan),
            label=label,
        )

    ax.set_yscale("log")

    ax.set(
        xlabel="PDHG iteration",
        ylabel="Weighted L2 residual",
        title="Constraint residuals",
    )

    ax.legend()
    ax.grid(True, alpha=0.25)

    figures["constraint_residuals"] = fig

    # --------------------------------------------------------
    # Final marginal paths in physical time
    # --------------------------------------------------------

    rho = result["rho"]
    Nt = rho.shape[0] - 1

    # Store only the 2D marginals needed for visualization.
    marginals = [
        [
            marginalize_terminal_density(
                rho[k],
                i,
                h,
            )
            for k in range(Nt + 1)
        ]
        for i in range(3)
    ]

    extent = [
        coordinates[0] - h / 2.0,
        coordinates[-1] + h / 2.0,
    ] * 2

    # Show at most five physical-time snapshots.
    nodes = np.unique(
        np.rint(
            np.linspace(
                0,
                Nt,
                min(Nt + 1, 5),
            )
        ).astype(int)
    )

    fig, axes = plt.subplots(
        3,
        len(nodes),
        figsize=(3 * len(nodes), 8),
        squeeze=False,
        layout="constrained",
    )

    for i in range(3):
        # One common color scale across physical time.
        vmax = max(
            float(np.max(marginals[i][k]))
            for k in nodes
        )

        for col, k in enumerate(nodes):
            image = axes[i, col].imshow(
                marginals[i][k].T,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                cmap="viridis",
                vmin=0.0,
                vmax=max(vmax, 1e-15),
            )

            if i == 0:
                axes[i, col].set_title(
                    f"t = {k * dt:.2f}"
                )

            axes[i, col].set_xlabel("x")

        axes[i, 0].set_ylabel(
            f"Marginal {i + 1}\ny"
        )

        fig.colorbar(
            image,
            ax=axes[i, :].tolist(),
            label="Density",
        )

    fig.suptitle(
        "Computed marginal evolution in physical time"
    )

    figures["marginal_evolution"] = fig

    # --------------------------------------------------------
    # Terminal marginal agreement
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(10, 9),
        layout="constrained",
    )

    for i in range(3):
        target = targets[i]
        computed = marginals[i][-1]
        error = computed - target

        vmax = max(
            float(np.max(target)),
            float(np.max(computed)),
            1e-15,
        )

        for col, density in enumerate(
            (target, computed)
        ):
            image = axes[i, col].imshow(
                density.T,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
            )

        fig.colorbar(
            image,
            ax=axes[i, :2].tolist(),
            label="Density",
        )

        error_limit = max(
            float(np.max(np.abs(error))),
            1e-15,
        )

        image = axes[i, 2].imshow(
            error.T,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            cmap="RdBu_r",
            vmin=-error_limit,
            vmax=error_limit,
        )

        fig.colorbar(
            image,
            ax=axes[i, 2],
            label="Computed - prescribed",
        )

        axes[i, 0].set_ylabel(
            f"Marginal {i + 1}\ny"
        )

        axes[i, 2].set_title(
            f"L2 error = {h * np.linalg.norm(error):.3e}"
        )

        for col in range(3):
            axes[i, col].set_xlabel("x")

    axes[0, 0].set_title("Prescribed")
    axes[0, 1].set_title("Computed")

    fig.suptitle("Terminal marginal agreement")

    figures["terminal_marginals"] = fig

    return figures


# ============================================================
# MAIN EXPERIMENT
# ============================================================


def main(
    grid_size=5,
    Nt=4,
    inner_iterations=100,
    theta2_degrees=30.0,
    theta3_degrees=-35.0,
    tau_rho=0.4,
    tau_m=0.4,
    tau_phi=0.4,
    verbose=True,
    print_every=10,
    output_dir="figures/inner_fixed_theta",
    show=True,
):
    start = perf_counter()

    if (
        not isinstance(grid_size, (int, np.integer))
        or grid_size < 3
        or grid_size % 2 == 0
    ):
        raise ValueError(
            "grid_size must be an odd integer >= 3."
        )

    if (
        not isinstance(Nt, (int, np.integer))
        or Nt < 1
    ):
        raise ValueError(
            "Nt must be a positive integer."
        )

    for name, value in (
        ("inner_iterations", inner_iterations),
        ("print_every", print_every),
    ):
        if (
            not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    h = 2.0 / grid_size
    dt = 1.0 / Nt

    coordinates = (
        -1.0
        + (np.arange(grid_size) + 0.5) * h
    )

    theta2, theta3 = np.deg2rad(
        [theta2_degrees, theta3_degrees]
    )

    cg_tolerance = 1e-10
    cg_max_iter = 500

    # --------------------------------------------------------
    # Prescribed terminal marginals
    # --------------------------------------------------------

    targets, _ = make_three_marginals(
        coordinates,
        h,
        rotation_mu2=30.0,
        rotation_mu3=-35.0,
        stretch_x_mu3=1.30,
        stretch_y_mu3=0.78,
        moon_sigma=0.10,
        moon_scale=0.60,
        n_curve=1200,
    )

    # --------------------------------------------------------
    # Initial iterates
    # --------------------------------------------------------

    rho0 = make_discrete_delta_origin(
        grid_size,
        h,
    )

    terminal = make_terminal_product_density(
        targets
    )

    rho = make_linear_initial_path(
        rho0,
        terminal,
        Nt,
    )

    momentum = make_zero_momentum(
        Nt,
        rho0.shape,
    )

    psis = [
        np.zeros_like(mu)
        for mu in targets
    ]

    # --------------------------------------------------------
    # Exactly one H1 continuity-dual bootstrap
    # --------------------------------------------------------

    phi, _, _, bootstrap_info = continuity_dual_update(
        np.zeros_like(rho[:-1]),
        rho,
        momentum,
        dt,
        h,
        theta2,
        theta3,
        tau_phi,
        cg_tolerance=cg_tolerance,
        cg_max_iter=cg_max_iter,
    )

    print(
        "\nFIXED-ANGLE MMOT EXPERIMENT\n"
        f"Grid: {grid_size}^6 | Nt: {Nt} | "
        f"PDHG iterations: {inner_iterations}\n"
        f"Fixed angles: ({theta2_degrees:g}, "
        f"{theta3_degrees:g}) degrees\n"
        f"Steps: ({tau_rho:g}, {tau_m:g}, {tau_phi:g})",
        flush=True,
    )

    if not bootstrap_info["converged"]:
        print(
            "H1 bootstrap did not reach its CG tolerance; "
            f"relative residual = "
            f"{bootstrap_info['relative_residual']:.3e}",
            flush=True,
        )

    # --------------------------------------------------------
    # Fixed-budget PDHG solve
    # --------------------------------------------------------

    solver_arguments = dict(
        rho_initial=rho,
        momentum_initial=momentum,
        phi_initial=phi,
        phi_previous_initial=phi.copy(),
        psis_initial=psis,
        target_marginals=targets,
        dt=dt,
        h=h,
        theta2=theta2,
        theta3=theta3,
        tau_rho=tau_rho,
        tau_m=tau_m,
        tau_phi=tau_phi,
        root_tolerance=1e-12,
        max_root_iter=60,
        cg_tolerance=cg_tolerance,
        cg_max_iter=cg_max_iter,
    )

    result, history = run_inner_with_progress(
        solver_arguments,
        inner_iterations=inner_iterations,
        verbose=verbose,
        print_every=print_every,
    )

    np.testing.assert_array_equal(
        result["rho"][0],
        rho0,
    )

    # --------------------------------------------------------
    # Concise final summary
    # --------------------------------------------------------

    print(
        f"\nCompleted {result['iterations']} PDHG iterations."
    )

    print(
        "PDHG barycentric action: "
        f"{result['pdhg_action']:.8e}"
    )

    for key, label in (
        ("continuity_norm", "Continuity residual"),
        ("marginal_norm", "Terminal marginal residual"),
        ("density_link_norm", "Density-link residual"),
        ("momentum_link_norm", "Momentum-link residual"),
    ):
        print(
            f"{label:28s}: {history[key][-1]:.6e}"
        )

    if result["unconverged_cg_solves"]:
        print(
            "Inner H1 solves missing CG tolerance: "
            f"{result['unconverged_cg_solves']}"
        )

    # --------------------------------------------------------
    # Save meaningful scalar history and figures
    # --------------------------------------------------------

    directory = Path(output_dir)
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savetxt(
        directory / "history.csv",
        np.column_stack(
            [history[key] for key in HISTORY_KEYS]
        ),
        delimiter=",",
        header=",".join(HISTORY_KEYS),
        comments="",
    )

    figures = plot_results(
        result,
        history,
        targets,
        coordinates,
        h,
        dt,
    )

    for name, figure in figures.items():
        figure.savefig(
            directory / f"{name}.png",
            dpi=300,
            bbox_inches="tight",
        )

    print(
        f"Elapsed time: {perf_counter() - start:.2f} s\n"
        f"Output: {directory.resolve()}"
    )

    if show:
        plt.show()
    else:
        for figure in figures.values():
            plt.close(figure)

    return result, history


if __name__ == "__main__":
    main(
        grid_size=9,
        Nt=4,
        inner_iterations=100,

        # Fixed angles; no angle optimization in this script.
        theta2_degrees=30.0,
        theta3_degrees=-35.0,

        # Your most recent experiment parameters.
        tau_rho=0.4,
        tau_m=0.4,
        tau_phi=0.4,

        # Change these two settings yourself.
        verbose=True,
        print_every=10,

        output_dir="figures/inner_fixed_theta",
        show=True,
    )