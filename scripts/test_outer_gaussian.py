"""Fixed-budget classical/invariant MMOT comparison."""

from pathlib import Path
from time import perf_counter
import json

import numpy as np
import matplotlib.pyplot as plt

from scripts.plot_gaussian_marginals import make_marginals, gaussian_disk_unnormalized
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


def pairwise_auxiliary_actions(r, z, dt, h, theta2, theta3):
    """Three contributions to J(r,z): (1/9) integral |Q_i^-1 z_i-Q_j^-1 z_j|²/r."""
    if np.any(r <= 0):
        raise ValueError("Auxiliary density must be strictly positive for pairwise action.")
    pairs = ((0, 1), (0, 2), (1, 2))
    actions = np.zeros(3)
    for k in range(r.shape[0]):
        time = (k + 0.5) * dt
        blocks = []
        for i, theta in enumerate((0.0, theta2, theta3)):
            c, s = np.cos(time * theta), np.sin(time * theta)
            x, y = z[k, ..., 2*i], z[k, ..., 2*i+1]
            blocks.append((c*x+s*y, -s*x+c*y))
        for p, (i, j) in enumerate(pairs):
            dx, dy = blocks[i][0]-blocks[j][0], blocks[i][1]-blocks[j][1]
            actions[p] += float(np.sum((dx*dx+dy*dy)/r[k])) * dt*h**6/9.0
    return actions


def plot_inputs(targets, coordinates, h, angles_degrees, normalizers):
    """Continuous inputs and exactly the cell averages used by the solver."""
    fine = np.linspace(-1.0, 1.0, 501)
    xx, yy = np.meshgrid(fine, fine, indexing="ij")
    continuous = [gaussian_disk_unnormalized(xx, yy, angle) / z
                  for angle, z in zip(angles_degrees, normalizers)]
    vmax = max(max(float(np.max(d)) for d in continuous), float(np.max(targets)))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), squeeze=False,
                             layout="constrained")
    for i, angle in enumerate(angles_degrees):
        for row, density in enumerate((continuous[i], targets[i])):
            ax = axes[row, i]
            im = ax.imshow(density.T, origin="lower", extent=(-1, 1, -1, 1),
                           interpolation="nearest", cmap="viridis", vmin=0, vmax=vmax)
            ax.add_patch(plt.Circle((0, 0), 1.0, fill=False,
                                    edgecolor="white", linewidth=0.9))
            ax.set(xlabel="x", xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
        axes[0, i].set_title(rf"$\mu_{{{i+1}}}$: {angle:g}°")
    axes[0, 0].set_ylabel("Continuous density\ny")
    axes[1, 0].set_ylabel(f"Grid cell averages ({len(coordinates)} × {len(coordinates)})\ny")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Density", shrink=0.8)
    fig.suptitle("Input marginals: continuous densities and solver discretization")
    return fig


def terminal_static_cost(rho_terminal, h, theta2, theta3):
    """Raw integral of (1/9) sum_{i<j}|R_i^-1 x_i-R_j^-1 x_j|^2."""
    n = rho_terminal.shape[0]
    x = -1.0 + (np.arange(n) + 0.5) * h
    gx, gy = np.meshgrid(x, x, indexing="ij")
    points = []
    for theta in (0.0, theta2, theta3):
        c, s = np.cos(theta), np.sin(theta)
        points.append((c * gx + s * gy, -s * gx + c * gy))
    total = 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        other = ({0, 1, 2} - {i, j}).pop()
        weights = rho_terminal.sum(axis=(2 * other, 2 * other + 1)) * h**6
        dx = points[i][0][:, :, None, None] - points[j][0][None, None, :, :]
        dy = points[i][1][:, :, None, None] - points[j][1][None, None, :, :]
        total += float(np.sum(weights * (dx * dx + dy * dy))) / 9.0
    return total


def terminal_pair_matrix(rho, coordinates, h, theta2, theta3, frame="original"):
    """Histogram all distinct coordinate-pair pushforwards of the terminal coupling.

    A rotated grid point is assigned to a bin; no interpolation or normalization
    is applied. Equal-width bins and edges cover the rotated square.
    """
    rho = np.asarray(rho, float)
    x = np.asarray(coordinates, float)
    n = x.size
    if rho.shape != (n,) * 6 or np.any(rho < 0) or not np.all(np.isfinite(rho)):
        raise ValueError("Expected a finite nonnegative six-dimensional terminal density.")
    if frame not in ("original", "aligned"):
        raise ValueError("frame must be original or aligned")
    angles = (0.0, theta2, theta3) if frame == "aligned" else (0.0, 0.0, 0.0)
    # Common fixed edges for both frames and both methods.
    bound = np.sqrt(2.0) * np.max(np.abs(x)) + 1e-12
    edges = np.linspace(-bound, bound, n + 1)
    gx, gy = np.meshgrid(x, x, indexing="ij")
    values = []
    for component, theta in enumerate(angles):
        c, s = np.cos(theta), np.sin(theta)
        shape = [1] * 6
        shape[2 * component] = n
        shape[2 * component + 1] = n
        values.extend([(c * gx + s * gy).reshape(shape),
                       (-s * gx + c * gy).reshape(shape)])
    weights = (rho * h**6).ravel()
    pair_mass = np.zeros((6, 6, n, n), float)
    for i in range(6):
        for j in range(i + 1, 6):
            u = np.broadcast_to(values[i], rho.shape).ravel()
            v = np.broadcast_to(values[j], rho.shape).ravel()
            pair_mass[i, j], _, _ = np.histogram2d(u, v, bins=(edges, edges), weights=weights)
            pair_mass[j, i] = pair_mass[i, j].T
    return {"pair_mass": pair_mass, "edges": edges, "total_mass": float(weights.sum()),
            "angles_used": np.array((0.0, theta2, theta3))}


def terminal_barycentric_maps(rho, coordinates, h, theta2=None, theta3=None):
    """Conditional means E[X2|X1] and E[X3|X1] in physical coordinates.

    These are conditional expectations of the computed discrete coupling, not
    necessarily Monge maps.  The angle arguments remain accepted for backwards
    compatibility; the plotted maps are deliberately in the original frame.
    """
    rho = np.asarray(rho, dtype=float)
    n = len(coordinates)
    gx, gy = np.meshgrid(coordinates, coordinates, indexing="ij")
    means = []
    first_mass = rho.sum(axis=(2, 3, 4, 5)) * h**6
    for j in (1, 2):
        other = 2 if j == 1 else 1
        pair = rho.sum(axis=(2 * other, 2 * other + 1)) * h**6
        den = pair.sum(axis=(2, 3))
        out = np.full((n, n, 2), np.nan)
        valid = den > max(1e-15, 1e-6 * float(den.max()))
        for k, coord in enumerate((gx, gy)):
            numerator = np.sum(pair * coord[None, None, :, :], axis=(2, 3))
            np.divide(numerator, den, out=out[..., k], where=valid)
        means.append(out)
    return {"means": np.array(means), "first_mass": first_mass}


def _bilinear_interpolate_vector(values, coordinates, xq, yq):
    """Bilinearly interpolate an (x,y,2) field, renormalizing finite corners."""
    c = np.asarray(coordinates)
    step = float(c[1] - c[0])
    u = np.clip((xq - c[0]) / step, 0, len(c) - 1)
    v = np.clip((yq - c[0]) / step, 0, len(c) - 1)
    i0, j0 = np.floor(u).astype(int), np.floor(v).astype(int)
    i1, j1 = np.minimum(i0 + 1, len(c) - 1), np.minimum(j0 + 1, len(c) - 1)
    a, b = u - i0, v - j0
    corners = ((i0, j0, (1-a)*(1-b)), (i1, j0, a*(1-b)),
               (i0, j1, (1-a)*b), (i1, j1, a*b))
    result = np.zeros(xq.shape + (2,), dtype=float)
    total = np.zeros(xq.shape, dtype=float)
    for ii, jj, weight in corners:
        corner = values[ii, jj]
        valid = np.all(np.isfinite(corner), axis=-1)
        w = weight * valid
        result += np.where(valid[..., None], corner, 0.0) * w[..., None]
        total += w
    np.divide(result, total[..., None], out=result, where=total[..., None] > 0)
    result[total <= 0] = np.nan
    return result


def plot_conditional_mean_comparison(maps, target_index, coordinates,
                                     angles_degrees, normalizers,
                                     shift=(2.15, 0.0), resolution=501,
                                     arrow_count=31):
    """High-resolution display of interpolated discrete conditional means.

    The translated target and arrows are for display only.  The map field is
    interpolated from the solver's discrete conditional means; it is not a
    newly solved continuous transport map.
    """
    if target_index not in (1, 2):
        raise ValueError("target_index must select marginal 2 or 3 (1 or 2).")
    fine = np.linspace(-1.0, 1.0, resolution)
    xx, yy = np.meshgrid(fine, fine, indexing="ij")
    source_density = (gaussian_disk_unnormalized(xx, yy, angles_degrees[0])
                      / normalizers[0])
    target_density = (gaussian_disk_unnormalized(xx, yy, angles_degrees[target_index])
                      / normalizers[target_index])
    aq = np.linspace(-0.92, 0.92, arrow_count)
    xq, yq = np.meshgrid(aq, aq, indexing="ij")
    in_disk = xq*xq + yq*yq < 0.94**2
    significant = source_density[
        np.clip(((xq + 1) * (resolution - 1) / 2).round().astype(int), 0, resolution-1),
        np.clip(((yq + 1) * (resolution - 1) / 2).round().astype(int), 0, resolution-1)
    ] > 0.04 * float(source_density.max())
    query_mask = in_disk & significant
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True,
                             layout="constrained")
    colors = {"classical": "tab:orange", "invariant": "tab:blue"}
    for ax, method in zip(axes, ("classical", "invariant")):
        field = maps[method]["means"][target_index - 1]
        interp = _bilinear_interpolate_vector(field, coordinates, xq, yq)
        valid = query_mask & np.all(np.isfinite(interp), axis=-1)
        ax.contour(xx.T, yy.T, source_density.T, levels=5, colors="0.35",
                   linewidths=0.75, alpha=0.75)
        ax.contour(xx.T + shift[0], yy.T + shift[1], target_density.T,
                   levels=5, colors="0.35", linewidths=0.75,
                   linestyles="--", alpha=0.75)
        ax.quiver(xq[valid], yq[valid],
                  interp[..., 0][valid] + shift[0] - xq[valid],
                  interp[..., 1][valid] + shift[1] - yq[valid],
                  angles="xy", scale_units="xy", scale=1,
                  color=colors[method], alpha=0.72, width=0.0035)
        ax.scatter([shift[0]], [shift[1]], s=8, color="0.3", zorder=4)
        ax.set(title=LABELS[method], xlabel="$x$",
               xlim=(-1.15, shift[0] + 1.15), ylim=(-1.15, 1.15), aspect="equal")
        ax.text(0, -1.08, "$\\mu_1$", ha="center", va="top")
        ax.text(shift[0], -1.08, rf"translated $\mu_{target_index+1}$",
                ha="center", va="top")
    axes[0].set_ylabel("$y$")
    fig.suptitle(rf"Interpolated conditional mean: $X_1 \mapsto \mathbb{{E}}[X_{target_index+1} \mid X_1]$"
                 "\nContours show continuous disk-supported marginals; target shift is display-only")
    return fig


def plot_terminal_matrix(data, methods, name, frame):
    """Show 15 pairwise coordinate laws with one scale shared by both methods."""
    edges = data["edges"]
    fig, axes = plt.subplots(6, 6, figsize=(12, 12), squeeze=False, layout="constrained")
    prefix = "x" if frame == "original" else "y"
    labels = tuple(rf"${prefix}_{{{i},{a}}}$" for i in (1, 2, 3) for a in (1, 2))
    vmax = max(float(methods[k]["pair_mass"].max()) for k in ("classical", "invariant"))
    for row in range(6):
        for col in range(6):
            ax = axes[row, col]
            if row <= col:
                ax.set_visible(False)
                continue
            image = ax.pcolormesh(edges, edges, data["pair_mass"][col, row].T,
                                  cmap="viridis", vmin=0, vmax=max(vmax, 1e-15), shading="flat")
            ax.set_aspect("equal")
            ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
            ax.tick_params(labelsize=7)
            if row == 5: ax.set_xlabel(labels[col])
            else: ax.tick_params(labelbottom=False)
            if col == 0: ax.set_ylabel(labels[row])
            else: ax.tick_params(labelleft=False)
    active = [axes[r, c] for r in range(6) for c in range(6) if r > c]
    fig.colorbar(image, ax=active, label="Terminal mass per bin", shrink=0.7)
    fig.suptitle(f"{LABELS[name]}: terminal pair projections ({frame} frame)\n"
                 "Common colour scale for both methods")
    return fig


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
    inner_history_path=None,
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
    inner_step_rows = []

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
            "outer | PDHG steps | auxiliary action | increment | "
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

        # Keep the diagnostics from every PDHG update, not only the value at
        # the end of this outer block. This makes oscillation visible and
        # leaves a partial CSV if a long run is interrupted.
        inner_fields = (
            "increment_norm", "barycentric_action", "auxiliary_action",
            "continuity_norm", "marginal_norm", "density_link_norm",
            "momentum_link_norm", "feasibility_norm",
        )
        for block_trace in result["inner_step_history"]:
            for k in range(len(block_trace["iteration"])):
                step_row = {
                    "pdhg_iteration": (outer - 1) * inner_iterations
                    + int(block_trace["iteration"][k])
                }
                step_row.update({key: float(block_trace[key][k])
                                 for key in inner_fields})
                inner_step_rows.append(step_row)
        if inner_history_path is not None:
            inner_columns = ("pdhg_iteration",) + inner_fields
            np.savetxt(
                inner_history_path,
                np.asarray([[row[key] for key in inner_columns]
                            for row in inner_step_rows]),
                delimiter=",",
                header=",".join(inner_columns),
                comments="",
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


def plot_comparison(histories, input_angles_degrees):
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
        ylabel="Total auxiliary barycentric action",
        title=(
            "Total action: classical and invariant MMOT"
        ),
    )

    ax.legend()
    ax.grid(True, alpha=0.25)

    figures["action_comparison"] = fig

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

    # Construction angles are references for the intended continuous targets;
    # sampling on a coarse grid can shift the discrete optimum.
    for i, color in ((1, "C0"), (2, "C1")):
        reference = input_angles_degrees[i] - input_angles_degrees[0]
        ax.axhline(reference, color=color, linestyle="--", alpha=0.65,
                   label=f"Reference {i + 1}: {reference:g}° (mod 180°)")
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

    Time snapshots are selected at the available nodes
    nearest to 0, 0.5, 0.7, 0.9, and 1. Duplicate nodes
    are removed for coarse time discretizations.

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

    # Select the available nodes closest to these times.
    # For Nt = 8, the selected times are:
    # 0, 0.500, 0.750, 0.875, and 1.000.
    desired_times = np.array(
        [0.0, 0.5, 0.7, 0.9, 1.0]
    )

    nodes = np.unique(
        np.floor(
            desired_times * Nt + 0.5
        ).astype(int)
    )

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


def pairwise_relative_positions(rho_terminal, coordinates, h, theta2, theta3, bins=41):
    """Project a terminal joint density to moving-frame differences.

    The angles are those used in the last completed inner block, so the
    projections and reported split action use the same rotation convention.
    Histograms contain probability mass; mean squared distances are computed
    from the grid points directly, without histogram discretization.
    """
    rho_terminal = np.asarray(rho_terminal, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    n = len(coordinates)
    if coordinates.ndim != 1 or rho_terminal.shape != (n,) * 6:
        raise ValueError("Expected a six-dimensional terminal density on the given grid.")
    if not np.all(np.isfinite(rho_terminal)) or np.any(rho_terminal < 0):
        raise ValueError("Terminal density must be finite and nonnegative.")
    if not np.isfinite(h) or h <= 0 or bins < 3 or bins % 2 == 0:
        raise ValueError("h must be positive and bins must be an odd integer >= 3.")

    # A rotated coordinate has magnitude at most sqrt(2)*max(abs(x));
    # this common range contains all pairwise differences for both methods.
    limit = max(2.0 * np.sqrt(2.0) * np.max(np.abs(coordinates)), h)
    limit = np.nextafter(limit, np.inf)
    edges = np.linspace(-limit, limit, bins + 1)
    angles = (0.0, float(theta2), float(theta3))
    x, y = np.meshgrid(coordinates, coordinates, indexing="ij")
    transformed = []
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        transformed.append((c * x + s * y, -s * x + c * y))

    histograms = []
    second_moments = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        other = ({0, 1, 2} - {i, j}).pop()
        # Summing the other component leaves the four coordinates (i,j).
        weights = rho_terminal.sum(axis=(2 * other, 2 * other + 1)) * h**6
        dx = transformed[i][0][:, :, None, None] - transformed[j][0][None, None, :, :]
        dy = transformed[i][1][:, :, None, None] - transformed[j][1][None, None, :, :]
        histogram, _, _ = np.histogram2d(
            dx.ravel(), dy.ravel(), bins=(edges, edges), weights=weights.ravel()
        )
        histograms.append(histogram)
        second_moments.append(float(np.sum(weights * (dx**2 + dy**2))))

    return {
        "mass": np.stack(histograms),
        "edges": edges,
        "second_moments": np.asarray(second_moments),
        "angles_used": np.asarray(angles),
        "terminal_mass": float(np.sum(rho_terminal) * h**6),
    }


def plot_pairwise_relative_positions(projections):
    """Compare pairwise terminal joint distributions in their moving frames."""
    classical = projections["classical"]
    invariant = projections["invariant"]
    edges = classical["edges"]
    if not np.array_equal(edges, invariant["edges"]):
        raise ValueError("Both methods must use the same histogram bins.")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), squeeze=False, layout="constrained")
    labels = ("1, 2", "1, 3", "2, 3")
    bin_area = (edges[1] - edges[0]) ** 2
    for col, label in enumerate(labels):
        vmax = max(classical["mass"][col].max(), invariant["mass"][col].max()) / bin_area
        for row, (name, data) in enumerate((("classical", classical), ("invariant", invariant))):
            image = axes[row, col].pcolormesh(
                edges, edges, (data["mass"][col] / bin_area).T,
                shading="flat", cmap="viridis", vmin=0.0, vmax=max(vmax, 1e-15),
            )
            axes[row, col].set_aspect("equal")
            axes[row, col].set_xlabel(r"$y_i^{(1)}-y_j^{(1)}$")
            if col == 0:
                axes[row, col].set_ylabel(LABELS[name] + "\n" + r"$y_i^{(2)}-y_j^{(2)}$")
            axes[row, col].set_title(
                f"Pair ({label}); " + r"$\int |y_i-y_j|^2\,d\pi$" +
                f" = {data['second_moments'][col]:.3g}"
            )
        fig.colorbar(image, ax=axes[:, col].tolist(), label="Mass per unit area")
    fig.suptitle("Terminal coupling: pairwise differences in the moving frame")
    return fig


PAIRS = ((0, 1), (0, 2), (1, 2))


def summarize_joint_path(rho, coordinates, h, dt, theta2, theta3, bins=None):
    """Return joint spread at each time and terminal cross-coordinate masses.

    rho has shape (Nt+1, N, N, N, N, N, N). Angles are the angles used
    for the final fixed-angle inner block; theta1 is fixed to zero.
    Grid cell masses are h**6 * rho; no normalization is imposed.
    """
    rho = np.asarray(rho, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    n = coordinates.size
    if coordinates.ndim != 1 or n < 2 or rho.ndim != 7 or rho.shape[1:] != (n,) * 6:
        raise ValueError("rho must have shape (Nt+1,) followed by six grid axes.")
    if not np.all(np.isfinite(rho)) or np.any(rho < 0):
        raise ValueError("rho must be finite and nonnegative.")
    if not np.isfinite(h) or h <= 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("h and dt must be positive and finite.")
    if not np.isclose((rho.shape[0] - 1) * dt, 1.0):
        raise ValueError("Expected equally spaced time nodes on [0, 1].")
    if not np.all(np.isfinite([theta2, theta3])):
        raise ValueError("Angles must be finite.")
    bins = n if bins is None else bins
    if not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2.")

    times = np.arange(rho.shape[0]) * dt
    grid_x, grid_y = np.meshgrid(coordinates, coordinates, indexing="ij")
    bound = max(np.sqrt(2.0) * np.max(np.abs(coordinates)), h)
    edges = np.linspace(-np.nextafter(bound, np.inf), np.nextafter(bound, np.inf), bins + 1)
    spreads = np.zeros(len(times))
    masses = np.zeros(len(times))
    terminal = np.zeros((3, 2, bins, bins))
    angles = (0.0, float(theta2), float(theta3))

    for k, time in enumerate(times):
        masses[k] = np.sum(rho[k]) * h**6
        points = []
        for angle in angles:
            c, s = np.cos(time * angle), np.sin(time * angle)
            points.append((c * grid_x + s * grid_y, -s * grid_x + c * grid_y))
        for p, (i, j) in enumerate(PAIRS):
            other = ({0, 1, 2} - {i, j}).pop()
            weights = rho[k].sum(axis=(2 * other, 2 * other + 1)) * h**6
            dx = points[i][0][:, :, None, None] - points[j][0][None, None, :, :]
            dy = points[i][1][:, :, None, None] - points[j][1][None, None, :, :]
            spreads[k] += np.sum(weights * (dx**2 + dy**2)) / 9.0
            if k == len(times) - 1:
                for axis in (0, 1):
                    u = np.broadcast_to(points[i][axis][:, :, None, None], weights.shape)
                    v = np.broadcast_to(points[j][axis][None, None, :, :], weights.shape)
                    terminal[p, axis], _, _ = np.histogram2d(
                        u.ravel(), v.ravel(), bins=(edges, edges), weights=weights.ravel()
                    )
    return {"times": times, "spread": spreads, "mass": masses,
            "terminal_cross_mass": terminal, "edges": edges,
            "angles_used": np.asarray(angles)}


def plot_joint_spread(data):
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for key, label, color in (("classical", "Classical MMOT", "tab:orange"),
                              ("invariant", "Invariant MMOT", "tab:blue")):
        ax.plot(data[key]["times"], data[key]["spread"], marker="o", label=label, color=color)
    ax.set(xlabel="Physical time", ylabel="Joint barycentric spread",
           title="Spread of the computed joint density")
    ax.grid(alpha=0.25)
    ax.legend()
    return fig


def plot_joint_cross_coordinates(data, axis=0):
    """Terminal distributions of (y_i^axis, y_j^axis), one panel per pair."""
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1.")
    edges = data["classical"]["edges"]
    if not np.array_equal(edges, data["invariant"]["edges"]):
        raise ValueError("Both methods must use identical bins.")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), squeeze=False, layout="constrained")
    labels = (("classical", "Classical"), ("invariant", "Invariant"))
    for p, (i, j) in enumerate(PAIRS):
        vmax = max(data[key]["terminal_cross_mass"][p, axis].max() for key, _ in labels)
        for row, (key, label) in enumerate(labels):
            ax = axes[row, p]
            image = ax.pcolormesh(edges, edges, data[key]["terminal_cross_mass"][p, axis].T,
                                  shading="flat", cmap="viridis", vmin=0, vmax=max(vmax, 1e-15))
            ax.plot([edges[0], edges[-1]], [edges[0], edges[-1]],
                    color="white", alpha=0.7, linewidth=0.8, linestyle="--")
            ax.set_aspect("equal")
            ax.set_xlabel(fr"$y_{{{i+1}}}^{{({axis+1})}}$")
            ax.set_ylabel(fr"$y_{{{j+1}}}^{{({axis+1})}}$")
            ax.set_title(f"{label}: pair ({i+1}, {j+1})", fontsize=10)
        fig.colorbar(image, ax=axes[:, p].tolist(), label="Mass per bin")
    fig.suptitle(f"Terminal joint projections: coordinate {axis + 1}")
    return fig


def main(
    grid_size=5,
    Nt=4,
    inner_iterations=4,
    outer_iterations=20,
    tau_rho=0.4,
    tau_m=0.4,
    tau_phi=0.4,
    tau_E=0.5,
    input_angles_degrees=(0.0, 30.0, -35.0),
    quadrature_order=8,
    verbose=True,
    print_every=2,
    output_dir="figures/article_disk_illustration",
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

    # The same cell-average construction used by plot_gaussian_marginals.py.
    input_angles_degrees = tuple(float(a) for a in input_angles_degrees)
    if len(input_angles_degrees) != 3 or not np.all(np.isfinite(input_angles_degrees)):
        raise ValueError("Provide exactly three finite input angles in degrees.")
    preview_coordinates, preview_h, targets, normalizers = make_marginals(
        angles=input_angles_degrees, n=grid_size, quadrature_order=quadrature_order)
    if not np.allclose(preview_coordinates, coordinates) or not np.isclose(preview_h, h):
        raise ValueError("Density and solver grid conventions do not agree.")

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
    # Save this figure before starting the potentially long solver runs.
    input_figure = plot_inputs(targets, coordinates, h, input_angles_degrees, normalizers)
    input_figure.savefig(directory / "input_marginals.png", dpi=300, bbox_inches="tight")
    plt.close(input_figure)
    print(f"Input figure saved: {directory / 'input_marginals.png'}", flush=True)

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
        "input_angles_degrees": input_angles_degrees,
        "quadrature_order": quadrature_order,
        "targets_exact_grid_rotations": False,
        "targets_note": "Rotated continuous Gaussian-shaped density cell-averaged and normalized separately; grid rotations are approximate.",
        "conditional_mean_visualization": {
            "map_definition": "Discrete terminal conditional expectation E[X_j | X_1] from the computed joint density, bilinearly interpolated for display.",
            "continuous_transport_map_claim": False,
            "target_display_shift": [2.15, 0.0],
            "target_shift_changes_solver_data": False,
            "plot_resolution": 501,
            "arrow_grid_points_per_axis": 31,
            "note": "Conditional expectations need not be Monge maps, and interpolation does not imply a finer continuous solve.",
        },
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

    conditional_maps = {}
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
            inner_history_path=directory / f"{name}_inner_history.csv",
        )

        np.testing.assert_array_equal(
            result["rho"][0],
            initial["rho_initial"][0],
        )

        # Save only the final joint density: it can be re-plotted without a new solve.
        np.savez_compressed(directory / f"{name}_terminal_joint.npz",
                            rho=result["rho"][-1], coordinates=coordinates, h=h,
                            theta2_used=summary["theta2_used"], theta3_used=summary["theta3_used"])
        # Maps are computed from the terminal joint density in physical
        # coordinates. Their later high-resolution rendering is interpolation.
        conditional_maps[name] = terminal_barycentric_maps(
            result["rho"][-1], coordinates, h,
            summary["theta2_used"], summary["theta3_used"])
        np.savez_compressed(
            directory / f"{name}_conditional_means.npz",
            means=conditional_maps[name]["means"],
            first_mass=conditional_maps[name]["first_mass"],
            coordinates=coordinates,
        )

        histories[name] = history
        summaries[name] = summary

        # Keep the iteration histories needed for the selected figures and
        # numerical checks; omit secondary cost decompositions from this run.
        keys = [
            "outer_iteration", "pdhg_iterations", "action",
            "main_increment_norm", "continuity_norm", "marginal_norm",
            "density_link_norm", "momentum_link_norm",
            "theta2_used", "theta3_used", "theta2_after", "theta3_after",
        ]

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

    figures = plot_comparison(histories, input_angles_degrees)
    figures["conditional_mean_1_to_2"] = plot_conditional_mean_comparison(
        conditional_maps, 1, coordinates, input_angles_degrees, normalizers)
    figures["conditional_mean_1_to_3"] = plot_conditional_mean_comparison(
        conditional_maps, 2, coordinates, input_angles_degrees, normalizers)

    for name, figure in figures.items():
        figure.savefig(
            directory / f"{name}.png",
            dpi=300,
            bbox_inches="tight",
        )

    print(
        "\nSaved focused figures, scalar histories, "
        "conditional means, and terminal densities in "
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
        outer_iterations=500,

        tau_rho=0.2,
        tau_m=0.2,
        tau_phi=0.2,

        tau_E=0.9,

        rho_floor=1e-8,

        input_angles_degrees=(0.0, 30.0, -35.0),
        quadrature_order=8,

        verbose=True,
        print_every=10,

        output_dir="figures/article_disk_illustration",
        show=False,
    )
