import numpy as np
import matplotlib.pyplot as plt

from invariant_mmot.marginals import (
    marginalize_terminal_density,
)


# ============================================================
# MARGINAL PATHS
# ============================================================


def compute_marginal_paths(
    rho,
    h,
):
    """
    Compute the three physical marginal paths

        mu_i(t_k) = (P_i)_# rho(t_k),

    for i = 1, 2, 3.

    Parameters
    ----------
    rho : ndarray
        Space-time joint density with shape

            (Nt + 1, N, N, N, N, N, N).

    h : float
        Spatial mesh size.

    Returns
    -------
    marginal_paths : list of ndarray
        Three arrays, each with shape

            (Nt + 1, N, N).
    """

    rho = np.asarray(
        rho,
        dtype=float,
    )

    if rho.ndim != 7:
        raise ValueError(
            "rho must have shape "
            "(Nt + 1, N1, N1, N2, N2, N3, N3)."
        )

    if h <= 0.0:
        raise ValueError(
            "h must be positive."
        )

    Nt_plus_one = (
        rho.shape[0]
    )

    marginal_paths = []

    for marginal_index in range(3):

        path = []

        for k in range(
            Nt_plus_one
        ):

            marginal = (
                marginalize_terminal_density(
                    rho[k],
                    marginal_index,
                    h,
                )
            )

            path.append(
                marginal
            )

        marginal_paths.append(
            np.asarray(
                path,
                dtype=float,
            )
        )

    return marginal_paths


# ============================================================
# TIME INDICES
# ============================================================


def default_time_indices(
    Nt,
):
    """
    Select a small number of representative physical times.

    For example, Nt = 4 gives

        [0, 1, 2, 3, 4].
    """

    if Nt < 1:
        raise ValueError(
            "Nt must be at least 1."
        )

    if Nt <= 4:
        return list(
            range(
                Nt + 1
            )
        )

    indices = np.linspace(
        0,
        Nt,
        5,
    )

    indices = np.rint(
        indices
    ).astype(int)

    return list(
        np.unique(
            indices
        )
    )


# ============================================================
# PHYSICAL MARGINAL EVOLUTION
# ============================================================


def plot_marginal_evolution(
    rho,
    coordinates,
    h,
    time_indices=None,
    title=None,
):
    """
    Plot the evolution of the three physical marginals.

    Rows correspond to

        marginal 1,
        marginal 2,
        marginal 3.

    Columns correspond to selected physical time nodes.

    Each displayed marginal is normalized by its own maximum value.
    This is intentional: the initial marginal is a discrete Dirac,
    whose peak value is much larger than the later smooth densities.
    Using one common color scale would therefore make the later
    marginals visually almost invisible.

    The normalization is only for visualization. The underlying
    marginal densities are not modified.

    Parameters
    ----------
    rho : ndarray
        Final space-time density.

    coordinates : ndarray
        One-dimensional cell-center coordinates.

    h : float
        Spatial mesh size.

    time_indices : sequence of int or None
        Time nodes to display.

        If None, representative nodes are chosen automatically.

    title : str or None
        Optional figure title.

    Returns
    -------
    fig, axes
    """

    rho = np.asarray(
        rho,
        dtype=float,
    )

    coordinates = np.asarray(
        coordinates,
        dtype=float,
    )

    Nt = (
        rho.shape[0]
        - 1
    )

    if time_indices is None:
        time_indices = (
            default_time_indices(
                Nt
            )
        )

    time_indices = list(
        time_indices
    )

    for k in time_indices:

        if (
            k < 0
            or
            k > Nt
        ):
            raise ValueError(
                f"Invalid time index {k}."
            )

    marginal_paths = (
        compute_marginal_paths(
            rho,
            h,
        )
    )

    n_columns = len(
        time_indices
    )

    fig, axes = plt.subplots(
        3,
        n_columns,
        figsize=(
            3.2 * n_columns,
            8.5,
        ),
        squeeze=False,
        constrained_layout=True,
    )

    extent = (
        coordinates[0] - 0.5 * h,
        coordinates[-1] + 0.5 * h,
        coordinates[0] - 0.5 * h,
        coordinates[-1] + 0.5 * h,
    )

    for i in range(3):

        for column, k in enumerate(
            time_indices
        ):

            ax = axes[
                i,
                column,
            ]

            marginal = np.asarray(
                marginal_paths[i][k],
                dtype=float,
            )

            panel_max = float(
                np.max(
                    marginal
                )
            )

            if panel_max > 0.0:

                displayed_marginal = (
                    marginal
                    / panel_max
                )

            else:

                displayed_marginal = (
                    marginal
                )

            image = ax.imshow(
                displayed_marginal.T,
                origin="lower",
                extent=extent,
                aspect="equal",
                vmin=0.0,
                vmax=1.0,
            )

            physical_time = (
                k / Nt
            )

            ax.set_title(
                f"t = {physical_time:.2f}"
            )

            if column == 0:

                ax.set_ylabel(
                    f"Marginal {i + 1}\n"
                    r"$x_2$"
                )

            else:

                ax.set_ylabel(
                    r"$x_2$"
                )

            ax.set_xlabel(
                r"$x_1$"
            )

        colorbar = fig.colorbar(
            image,
            ax=axes[i, :],
            shrink=0.8,
        )

        colorbar.set_label(
            "Relative density"
        )

    if title is not None:

        fig.suptitle(
            title,
            fontsize=14,
        )

    return (
        fig,
        axes,
    )

# ============================================================
# FINAL MARGINALS VS TARGETS
# ============================================================


def plot_final_marginals_vs_targets(
    rho,
    target_marginals,
    coordinates,
    h,
    title=None,
):
    """
    Compare each final marginal

        (P_i)_# rho_1

    with its prescribed target mu_i.

    The first row contains the computed marginals.
    The second row contains the targets.
    The third row contains

        computed - target.

    Parameters
    ----------
    rho : ndarray
        Final space-time density.

    target_marginals : sequence of ndarray
        Three prescribed terminal marginals.

    coordinates : ndarray
        Spatial cell centers.

    h : float
        Mesh size.

    title : str or None

    Returns
    -------
    fig, axes
    """

    rho = np.asarray(
        rho,
        dtype=float,
    )

    if len(
        target_marginals
    ) != 3:
        raise ValueError(
            "Exactly three target marginals are required."
        )

    computed = [
        marginalize_terminal_density(
            rho[-1],
            i,
            h,
        )
        for i in range(3)
    ]

    extent = (
        coordinates[0] - 0.5 * h,
        coordinates[-1] + 0.5 * h,
        coordinates[0] - 0.5 * h,
        coordinates[-1] + 0.5 * h,
    )

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(
            10,
            9,
        ),
        constrained_layout=True,
    )

    for i in range(3):

        target = np.asarray(
            target_marginals[i],
            dtype=float,
        )

        final = np.asarray(
            computed[i],
            dtype=float,
        )

        difference = (
            final
            - target
        )

        vmax = max(
            float(
                np.max(
                    final
                )
            ),
            float(
                np.max(
                    target
                )
            ),
        )

        im0 = axes[
            0,
            i,
        ].imshow(
            final.T,
            origin="lower",
            extent=extent,
            aspect="equal",
            vmin=0.0,
            vmax=vmax,
        )

        axes[
            0,
            i,
        ].set_title(
            f"Computed marginal {i + 1}"
        )

        axes[
            1,
            i,
        ].imshow(
            target.T,
            origin="lower",
            extent=extent,
            aspect="equal",
            vmin=0.0,
            vmax=vmax,
        )

        axes[
            1,
            i,
        ].set_title(
            f"Target marginal {i + 1}"
        )

        difference_scale = max(
            float(
                np.max(
                    np.abs(
                        difference
                    )
                )
            ),
            1e-15,
        )

        im2 = axes[
            2,
            i,
        ].imshow(
            difference.T,
            origin="lower",
            extent=extent,
            aspect="equal",
            vmin=-difference_scale,
            vmax=difference_scale,
        )

        axes[
            2,
            i,
        ].set_title(
            "Computed - target"
        )

        for row in range(3):

            axes[
                row,
                i,
            ].set_xlabel(
                r"$x_1$"
            )

            axes[
                row,
                i,
            ].set_ylabel(
                r"$x_2$"
            )

        fig.colorbar(
            im0,
            ax=axes[
                0:2,
                i,
            ],
            shrink=0.75,
        )

        fig.colorbar(
            im2,
            ax=axes[
                2,
                i,
            ],
            shrink=0.75,
        )

    if title is not None:

        fig.suptitle(
            title,
            fontsize=14,
        )

    return (
        fig,
        axes,
    )


# ============================================================
# ANGLE EVOLUTION
# ============================================================


def plot_angle_evolution(
    history,
    title="Skew-angle evolution",
):
    """
    Plot theta2 and theta3 in degrees versus outer iteration.
    """

    iterations = np.asarray(
        history[
            "outer_iteration"
        ],
        dtype=int,
    )

    angle2 = np.asarray(
        history[
            "angle2_degrees"
        ],
        dtype=float,
    )

    angle3 = np.asarray(
        history[
            "angle3_degrees"
        ],
        dtype=float,
    )

    fig, ax = plt.subplots(
        figsize=(7, 4.5),
        constrained_layout=True,
    )

    ax.plot(
        iterations,
        angle2,
        label=r"$\theta_2$",
    )

    ax.plot(
        iterations,
        angle3,
        label=r"$\theta_3$",
    )

    ax.axhline(
        0.0,
        linewidth=1.0,
    )

    ax.set_xlabel(
        "Outer iteration"
    )

    ax.set_ylabel(
        "Angle (degrees)"
    )

    ax.set_title(
        title
    )

    ax.legend()

    return (
        fig,
        ax,
    )


# ============================================================
# KINETIC ACTION
# ============================================================


def plot_kinetic_action(
    history,
    title="Kinetic action",
):
    """
    Plot the kinetic action after each outer inner block.
    """

    iterations = np.asarray(
        history[
            "outer_iteration"
        ],
        dtype=int,
    )

    action = np.asarray(
        history[
            "kinetic_action"
        ],
        dtype=float,
    )

    fig, ax = plt.subplots(
        figsize=(7, 4.5),
        constrained_layout=True,
    )

    ax.plot(
        iterations,
        action,
    )

    ax.set_xlabel(
        "Outer iteration"
    )

    ax.set_ylabel(
        "Kinetic action"
    )

    ax.set_title(
        title
    )

    return (
        fig,
        ax,
    )


# ============================================================
# CONSTRAINT RESIDUALS
# ============================================================


def plot_constraint_residuals(
    history,
    log_scale=True,
    title="Constraint residuals",
):
    """
    Plot continuity and terminal-marginal residuals separately.

    We deliberately do not plot the combined feasibility norm
    because the two individual residuals are more informative.
    """

    iterations = np.asarray(
        history[
            "outer_iteration"
        ],
        dtype=int,
    )

    continuity = np.asarray(
        history[
            "continuity_norm"
        ],
        dtype=float,
    )

    marginals = np.asarray(
        history[
            "marginal_norm"
        ],
        dtype=float,
    )

    fig, ax = plt.subplots(
        figsize=(7, 4.5),
        constrained_layout=True,
    )

    ax.plot(
        iterations,
        continuity,
        label="Continuity",
    )

    ax.plot(
        iterations,
        marginals,
        label="Terminal marginals",
    )

    if log_scale:
        ax.set_yscale(
            "log"
        )

    ax.set_xlabel(
        "Outer iteration"
    )

    ax.set_ylabel(
        "Residual norm"
    )

    ax.set_title(
        title
    )

    ax.legend()

    return (
        fig,
        ax,
    )