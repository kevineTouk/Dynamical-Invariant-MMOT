"""Fixed-budget classical/invariant MMOT comparison."""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import matplotlib.pyplot as plt

from invariant_mmot.benchmarks import make_three_marginals
from invariant_mmot.solver import solve_mmot
from invariant_mmot.diagnostics import main_variables_increment_norm
from invariant_mmot.continuity import continuity_residual
from invariant_mmot.marginals import (
    marginalize_terminal_density,
    terminal_marginal_residuals,
)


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

LABELS = {
    "classical": "Classical MMOT",
    "invariant": "Invariant MMOT",
}

COLORS = {
    "classical": "tab:orange",
    "invariant": "tab:blue",
}


def make_initial_state(grid_size, Nt, h, targets):
    """
    Construct the initial split state.

    The product coupling is only an initialization:
    the terminal coupling remains free.
    """

    rho0 = np.zeros(
        (grid_size,) * 6,
        dtype=float,
    )

    rho0[(grid_size // 2,) * 6] = h**-6

    mu1, mu2, mu3 = targets

    terminal = (
        mu1[:, :, None, None, None, None]
        * mu2[None, None, :, :, None, None]
        * mu3[None, None, None, None, :, :]
    )

    rho = np.stack(
        [
            (1.0 - k / Nt) * rho0
            + (k / Nt) * terminal
            for k in range(Nt + 1)
        ]
    )

    rho[0] = rho0

    momentum = []

    for axis in range(6):
        shape = list(rho0.shape)
        shape[axis] -= 1

        momentum.append(
            np.zeros(
                (Nt,) + tuple(shape),
                dtype=float,
            )
        )

    return {
        "rho_initial": rho,
        "momentum_initial": momentum,
        "phi_initial": None,
        "psis_initial": [
            np.zeros_like(mu)
            for mu in targets
        ],
    }


def run_method(
    initial,
    targets,
    dt,
    h,
    inner_iterations,
    outer_iterations,
    tau_rho,
    tau_m,
    tau_phi,
    tau_E,
    invariant,
    verbose,
    print_every,
    *,
    rho_floor,
):
    """
    Perform one outer step per solve_mmot call.

    The first call performs the H1 bootstrap. Later calls
    preserve the complete split state and do not bootstrap again.

    The action and continuity residual are evaluated at the
    angles used by the completed inner block.

    The first main-variable increment starts from the supplied
    initial state. When phi_initial is None, the initial phi
    is the zero seed, so the first increment includes bootstrap.
    """

    rho_floor = np.asarray(
        rho_floor,
        dtype=float,
    )

    if (
        rho_floor.ndim != 0
        or not np.isfinite(rho_floor)
        or rho_floor <= 0.0
    ):
        raise ValueError(
            "rho_floor must be a finite positive scalar."
        )

    rho_floor = float(rho_floor)

    arguments = dict(initial)

    theta2 = 0.0
    theta3 = 0.0

    history = {
        key: []
        for key in (
            "outer_iteration",
            "pdhg_iterations",
            "action",
            "main_increment_norm",
            "continuity_norm",
            "marginal_norm",
            "density_link_norm",
            "momentum_link_norm",
            "theta2_used",
            "theta3_used",
            "theta2_after",
            "theta3_after",
            "action_derivative2",
            "action_derivative3",
            "continuity_derivative2",
            "continuity_derivative3",
        )
    }

    method = (
        "invariant"
        if invariant
        else "classical"
    )

    label = LABELS[method]

    start = perf_counter()

    if verbose:
        print(
            f"\n{label}",
            flush=True,
        )

        print(
            "outer | PDHG steps | action | increment | "
            "continuity | marginals | r-link | z-link | "
            "angles after (deg)",
            flush=True,
        )

    for outer in range(
        1,
        outer_iterations + 1,
    ):
        used2 = theta2
        used3 = theta3

        # Keep the starting main variables for this block.
        old_rho = np.array(
            arguments["rho_initial"],
            copy=True,
        )

        old_momentum = [
            np.array(component, copy=True)
            for component in arguments["momentum_initial"]
        ]

        old_phi = arguments["phi_initial"]

        if old_phi is None:
            # solve_mmot starts the H1 bootstrap from zero.
            old_phi = np.zeros_like(old_rho[:-1])
        else:
            old_phi = np.array(
                old_phi,
                copy=True,
            )

        result, block = solve_mmot(
            **arguments,
            target_marginals=targets,
            dt=dt,
            h=h,
            tau_rho=tau_rho,
            tau_m=tau_m,
            tau_phi=tau_phi,
            inner_iterations=inner_iterations,
            outer_iterations=1,
            invariant=invariant,
            theta2_initial=theta2,
            theta3_initial=theta3,
            tau_E=tau_E if invariant else None,
            bootstrap_phi=(outer == 1),
            root_tolerance=1e-12,
            max_root_iter=60,
            cg_tolerance=1e-10,
            cg_max_iter=500,
            verbose=False,
            rho_floor=rho_floor,
        )

        if (
            outer == 1
            and not result["bootstrap_cg"]["converged"]
        ):
            print(
                f"{label}: bootstrap CG did not "
                "reach its tolerance.",
                flush=True,
            )

        if (
            result["rho_floor"] != rho_floor
            or np.any(result["r"] < rho_floor)
        ):
            raise RuntimeError(
                f"{label}: auxiliary density floor "
                "was not preserved."
            )

        theta2 = result["theta2"]
        theta3 = result["theta3"]

        # Action at the angles used by this inner block.
        action = float(
            block["inner_auxiliary_action"][0]
        )

        if not np.isfinite(action):
            raise RuntimeError(
                f"{label}: nonfinite split objective "
                f"at outer step {outer}."
            )

        # Product-space increment of (rho, momentum, phi).
        main_increment = main_variables_increment_norm(
            old_rho,
            old_momentum,
            old_phi,
            result["rho"],
            result["momentum"],
            result["phi"],
            dt,
            h,
        )

        continuity = continuity_residual(
            result["rho"],
            result["momentum"],
            dt,
            h,
            used2,
            used3,
        )

        marginal_residuals = terminal_marginal_residuals(
            result["rho"][-1],
            targets,
            h,
        )

        row = {
            "outer_iteration": outer,

            "pdhg_iterations": (
                outer * inner_iterations
            ),

            "action": action,

            "main_increment_norm": main_increment,

            "continuity_norm": float(
                np.sqrt(
                    dt
                    * h**6
                    * np.sum(continuity**2)
                )
            ),

            "marginal_norm": float(
                np.sqrt(
                    h**2
                    * sum(
                        np.sum(value**2)
                        for value in marginal_residuals
                    )
                )
            ),

            "density_link_norm": result[
                "density_link_norm"
            ],

            "momentum_link_norm": result[
                "momentum_link_norm"
            ],

            "theta2_used": used2,
            "theta3_used": used3,

            "theta2_after": theta2,
            "theta3_after": theta3,
        }

        for key in (
            "action_derivative2",
            "action_derivative3",
            "continuity_derivative2",
            "continuity_derivative3",
        ):
            row[key] = block[key][0]

        for key in history:
            history[key].append(
                row[key]
            )

        if verbose and (
            outer == 1
            or outer % print_every == 0
            or outer == outer_iterations
        ):
            print(
                f"{outer:5d} | "
                f"{outer * inner_iterations:10d} | "
                f"{action:.6e} | "
                f"{main_increment:.3e} | "
                f"{row['continuity_norm']:.3e} | "
                f"{row['marginal_norm']:.3e} | "
                f"{row['density_link_norm']:.3e} | "
                f"{row['momentum_link_norm']:.3e} | "
                f"({np.rad2deg(theta2):.3f}, "
                f"{np.rad2deg(theta3):.3f})",
                flush=True,
            )

        # Exact continuation, including previous dual iterates.
        arguments = {
            key + "_initial": result[key]
            for key in STATE_KEYS
        }

    summary = {
        key: history[key][-1]
        for key in history
    }

    summary.update(
        elapsed_seconds=(
            perf_counter() - start
        ),

        total_inner_iterations=(
            inner_iterations * outer_iterations
        ),

        bootstrap_h1_solves=1,

        rho_floor=rho_floor,
    )

    return result, history, summary


def plot_comparison(histories):
    figures = {}

    # --------------------------------------------------------
    # Split barycentric action
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 4),
        layout="constrained",
    )

    for name, history in histories.items():
        ax.plot(
            history["pdhg_iterations"],
            history["action"],
            label=LABELS[name],
            color=COLORS[name],
        )

    ax.set(
        xlabel="Cumulative PDHG iterations",
        ylabel="Split PDHG barycentric action",
        title=(
            "Action at the end of each "
            "fixed-angle inner block"
        ),
    )

    ax.legend()
    ax.grid(True, alpha=0.25)

    figures["action_comparison"] = fig

    # --------------------------------------------------------
    # Main-variable outer increment
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 4),
        layout="constrained",
    )

    for name, history in histories.items():
        values = np.asarray(
            history["main_increment_norm"],
            dtype=float,
        )

        ax.plot(
            history["pdhg_iterations"],

            np.where(
                values > 0.0,
                values,
                np.nan,
            ),

            label=LABELS[name],
            color=COLORS[name],
        )

    ax.set_yscale("log")

    ax.set(
        xlabel="Cumulative PDHG iterations",
        ylabel=r"Increment norm $(\rho,m,\phi)$",
        title="Main-variable increment per outer block",
    )

    ax.legend()
    ax.grid(True, alpha=0.25)

    figures["main_increment_comparison"] = fig

    # --------------------------------------------------------
    # Invariant angles
    # --------------------------------------------------------

    history = histories["invariant"]

    fig, ax = plt.subplots(
        figsize=(7, 4),
        layout="constrained",
    )

    for i in (2, 3):
        ax.plot(
            [0] + history["pdhg_iterations"],

            np.rad2deg(
                [history[f"theta{i}_used"][0]]
                + history[f"theta{i}_after"]
            ),

            label=rf"$\theta_{i}$",
        )

    ax.set(
        xlabel="Cumulative PDHG iterations",
        ylabel="Angle (degrees)",
        title="Invariant MMOT angle updates",
    )

    ax.legend()
    ax.grid(True, alpha=0.25)

    figures["angle_evolution"] = fig

    return figures


def marginal_paths(rho, h):
    """
    Compute the 2D marginals of the final density path.

    No history of 6D solver iterates is stored.
    """

    return np.stack(
        [
            [
                marginalize_terminal_density(
                    rho[k],
                    i,
                    h,
                )
                for k in range(rho.shape[0])
            ]
            for i in range(3)
        ]
    )


def plot_marginals(
    paths,
    targets,
    coordinates,
    h,
    dt,
):
    """
    Plot marginal evolution and terminal agreement.

    Time snapshots are selected automatically:

    - If Nt + 1 <= 9, show every time node.
    - Otherwise, show nine approximately evenly spaced nodes,
      including the initial and terminal times.

    For each marginal and selected time, the classical and
    invariant figures use the same color scale. Different
    times have separate color scales.

    Contours interpolate between computed cell-center values.
    They do not increase the spatial resolution.

    The initial discrete Dirac is displayed as finite-volume
    cells.
    """

    figures = {}

    extent = [
        coordinates[0] - h / 2.0,
        coordinates[-1] + h / 2.0,
    ] * 2

    domain_limits = (
        coordinates[0] - h / 2.0,
        coordinates[-1] + h / 2.0,
    )

    Nt = paths["classical"].shape[1] - 1

    if paths["invariant"].shape[1] != Nt + 1:
        raise ValueError(
            "Classical and invariant paths must have "
            "the same number of time nodes."
        )

    # Show all nodes for Nt <= 8; otherwise select
    # nine approximately evenly spaced nodes.
    number_of_snapshots = min(
        Nt + 1,
        9,
    )

    nodes = np.floor(
        np.linspace(
            0,
            Nt,
            number_of_snapshots,
        )
        + 0.5
    ).astype(int)

    def density_contour(
        ax,
        density,
        vmax,
    ):
        levels = np.linspace(
            0.0,
            max(vmax, 1e-15),
            21,
        )

        return ax.contourf(
            coordinates,
            coordinates,
            density.T,
            levels=levels,
            cmap="viridis",
            extend="max",
        )

    # ========================================================
    # MARGINAL EVOLUTION
    # ========================================================

    for name, data in paths.items():
        fig, axes = plt.subplots(
            3,
            len(nodes),
            figsize=(
                3.2 * len(nodes),
                8,
            ),
            squeeze=False,
            layout="constrained",
        )

        for i in range(3):
            for col, k in enumerate(nodes):

                # At a given time and for a given marginal,
                # use the same scale for both methods.
                vmax = max(
                    float(np.max(path[i, k]))
                    for path in paths.values()
                )

                if k == 0:
                    # The initial Dirac is represented by
                    # a single finite-volume cell.
                    image = axes[i, col].imshow(
                        data[i, k].T,
                        origin="lower",
                        extent=extent,
                        interpolation="nearest",
                        cmap="viridis",
                        vmin=0.0,
                        vmax=max(vmax, 1e-15),
                    )

                else:
                    image = density_contour(
                        axes[i, col],
                        data[i, k],
                        vmax,
                    )

                fig.colorbar(
                    image,
                    ax=axes[i, col],
                    label="Density",
                )

                if i == 0:
                    axes[i, col].set_title(
                        f"t = {k * dt:.3f}"
                    )

                axes[i, col].set(
                    xlabel="x",
                    xlim=domain_limits,
                    ylim=domain_limits,
                )

                axes[i, col].set_aspect("equal")

            axes[i, 0].set_ylabel(
                f"Marginal {i + 1}\ny"
            )

        fig.suptitle(
            LABELS[name]
            + f" — marginal evolution (N={len(coordinates)})"
        )

        figures[
            name + "_marginal_evolution"
        ] = fig

    # ========================================================
    # TERMINAL MARGINAL COMPARISON
    # ========================================================

    fig, axes = plt.subplots(
        3,
        5,
        figsize=(17, 9),
        layout="constrained",
    )

    for i in range(3):
        target = targets[i]

        classical = paths["classical"][i, -1]
        invariant = paths["invariant"][i, -1]

        # Common density scale for prescribed, classical,
        # and invariant terminal marginals.
        vmax = max(
            float(np.max(density))
            for density in (
                target,
                classical,
                invariant,
            )
        )

        for col, density in enumerate(
            (
                target,
                classical,
                invariant,
            )
        ):
            image = density_contour(
                axes[i, col],
                density,
                vmax,
            )

        fig.colorbar(
            image,
            ax=axes[i, :3].tolist(),
            label="Density",
        )

        errors = (
            classical - target,
            invariant - target,
        )

        # Common signed-error scale for both methods.
        limit = max(
            max(
                float(np.max(np.abs(error)))
                for error in errors
            ),
            1e-15,
        )

        levels = np.linspace(
            -limit,
            limit,
            21,
        )

        for col, error in enumerate(
            errors,
            start=3,
        ):
            image = axes[i, col].contourf(
                coordinates,
                coordinates,
                error.T,
                levels=levels,
                cmap="RdBu_r",
                extend="both",
            )

            axes[i, col].set_title(
                "L2 error = "
                f"{h * np.linalg.norm(error):.2e}"
            )

        fig.colorbar(
            image,
            ax=axes[i, 3:].tolist(),
            label="Computed - target",
        )

        axes[i, 0].set_ylabel(
            f"Marginal {i + 1}\ny"
        )

        for ax in axes[i]:
            ax.set(
                xlabel="x",
                xlim=domain_limits,
                ylim=domain_limits,
            )

            ax.set_aspect("equal")

    for col, title in enumerate(
        (
            "Prescribed",
            "Classical",
            "Invariant",
        )
    ):
        axes[0, col].set_title(title)

    fig.suptitle(
        f"Terminal marginals (N={len(coordinates)}); "
        "errors: classical, invariant"
    )

    figures["terminal_comparison"] = fig
    return figures



def main(
    grid_size=5,
    Nt=4,
    inner_iterations=4,
    outer_iterations=20,
    tau_rho=0.4,
    tau_m=0.4,
    tau_phi=0.4,
    tau_E=0.5,
    stretch_x_mu3=1.0,
    stretch_y_mu3=1.0,
    verbose=True,
    print_every=2,
    output_dir="figures/outer_comparison_contour",
    show=False,
    rho_floor=1e-8,
):
    for name, value in (
        ("grid_size", grid_size),
        ("Nt", Nt),
        ("inner_iterations", inner_iterations),
        ("outer_iterations", outer_iterations),
        ("print_every", print_every),
    ):
        if (
            not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    if (
        grid_size < 3
        or grid_size % 2 == 0
    ):
        raise ValueError(
            "Use an odd grid_size >= 3."
        )

    rho_floor = np.asarray(
        rho_floor,
        dtype=float,
    )

    if (
        rho_floor.ndim != 0
        or not np.isfinite(rho_floor)
        or rho_floor <= 0.0
    ):
        raise ValueError(
            "rho_floor must be a finite positive scalar."
        )

    rho_floor = float(rho_floor)

    h = 2.0 / grid_size
    dt = 1.0 / Nt

    coordinates = (
        -1.0
        + (np.arange(grid_size) + 0.5) * h
    )

    targets, _ = make_three_marginals(
        coordinates,
        h,
        rotation_mu2=30.0,
        rotation_mu3=-35.0,
        stretch_x_mu3=stretch_x_mu3,
        stretch_y_mu3=stretch_y_mu3,
        moon_sigma=0.10,
        moon_scale=0.60,
        n_curve=1200,
    )

    initial = make_initial_state(
        grid_size,
        Nt,
        h,
        targets,
    )

    directory = Path(output_dir)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    configuration = {
        "grid_size": grid_size,
        "Nt": Nt,
        "inner_iterations": inner_iterations,
        "outer_iterations": outer_iterations,
        "tau_rho": tau_rho,
        "tau_m": tau_m,
        "tau_phi": tau_phi,
        "tau_E": tau_E,
        "rho_floor": rho_floor,
        "domain_volume": float(
            (grid_size * h)**6
        ),
        "rho_floor_times_domain_volume": float(
            rho_floor * (grid_size * h)**6
        ),
        "stretch_x_mu3": stretch_x_mu3,
        "stretch_y_mu3": stretch_y_mu3,
    }

    (directory / "configuration.json").write_text(
        json.dumps(
            configuration,
            indent=2,
        )
    )

    print(
        f"\nMMOT comparison | grid {grid_size}^6 | "
        f"Nt = {Nt} | "
        f"{inner_iterations} x {outer_iterations} = "
        f"{inner_iterations * outer_iterations} "
        "PDHG steps per method\n"
        f"Auxiliary density floor: {rho_floor:.3e} "
        "(floor x domain volume = "
        f"{rho_floor * (grid_size * h)**6:.3e})",
        flush=True,
    )

    paths = {}
    histories = {}
    summaries = {}

    for name in (
        "classical",
        "invariant",
    ):
        result, history, summary = run_method(
            initial,
            targets,
            dt,
            h,
            inner_iterations,
            outer_iterations,
            tau_rho,
            tau_m,
            tau_phi,
            tau_E,
            invariant=(name == "invariant"),
            verbose=verbose,
            print_every=print_every,
            rho_floor=rho_floor,
        )

        np.testing.assert_array_equal(
            result["rho"][0],
            initial["rho_initial"][0],
        )

        paths[name] = marginal_paths(
            result["rho"],
            h,
        )

        histories[name] = history
        summaries[name] = summary

        keys = list(history)

        np.savetxt(
            directory / f"{name}_history.csv",

            np.column_stack(
                [
                    history[key]
                    for key in keys
                ]
            ),

            delimiter=",",
            header=",".join(keys),
            comments="",
        )

        np.savez_compressed(
            directory / f"{name}_marginals.npz",
            marginals=paths[name],
            targets=np.stack(targets),
            coordinates=coordinates,
            times=np.arange(Nt + 1) * dt,
            rho_floor=rho_floor,
        )

        print(
            f"\n{LABELS[name]}: "
            f"action = {summary['action']:.6e}, "
            f"increment = {summary['main_increment_norm']:.3e}, "
            f"continuity = {summary['continuity_norm']:.3e}, "
            f"marginals = {summary['marginal_norm']:.3e}, "
            f"r-link = {summary['density_link_norm']:.3e}, "
            f"z-link = {summary['momentum_link_norm']:.3e}, "
            f"time = {summary['elapsed_seconds']:.2f} s",
            flush=True,
        )

        del result

    (directory / "summary.json").write_text(
        json.dumps(
            summaries,
            indent=2,
        )
    )

    figures = plot_comparison(histories)

    figures.update(
        plot_marginals(
            paths,
            targets,
            coordinates,
            h,
            dt,
        )
    )

    for name, figure in figures.items():
        figure.savefig(
            directory / f"{name}.png",
            dpi=300,
            bbox_inches="tight",
        )

    print(
        "\nSaved figures, scalar histories, "
        "and marginal densities in "
        f"{directory.resolve()}"
    )

    if show:
        plt.show()
    else:
        for figure in figures.values():
            plt.close(figure)

    return summaries, histories


if __name__ == "__main__":
    main(
        grid_size=7,
        Nt=8,

        # Identical fixed budgets for both methods.
        inner_iterations=3,
        outer_iterations=150,

        tau_rho=0.6,
        tau_m=0.6,
        tau_phi=0.6,

        tau_E=0.8,

        rho_floor=1e-8,

        stretch_x_mu3=1.0,
        stretch_y_mu3=1.0,

        verbose=True,
        print_every=10,

        output_dir="figures/outer_comparison_contour",
        show=False,
    )