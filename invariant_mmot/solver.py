"""Fixed-budget split MMOT solver with an H1 dual bootstrap."""

from time import perf_counter

import numpy as np

from invariant_mmot.inner_solver import (
    solve_inner,
    copy_momentum,
    copy_psis,
    continuity_residual_norm,
    marginal_residual_norm,
    combined_feasibility_norm,
)
from invariant_mmot.dual import continuity_dual_update
from invariant_mmot.skew_update import (
    update_skew_parameters,
    skew_angles_degrees,
)
from invariant_mmot.diagnostics import product_increment_norm
from invariant_mmot.averaging_operators import (
    time_average,
    center_momentum_to_cells,
    split_three_momentum_blocks,
)
from invariant_mmot.barycentric_action import barycentric_action
from invariant_mmot.continuity import continuity_residual
from invariant_mmot.marginals import terminal_marginal_residuals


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


# ============================================================
# HELPERS
# ============================================================


def _validate_rho_floor(value):
    value = np.asarray(value, dtype=float)

    if (
        value.ndim != 0
        or not np.isfinite(value)
        or value < 0.0
    ):
        raise ValueError(
            "rho_floor must be a finite nonnegative scalar."
        )

    return float(value)


def _copy(value, name, shape=None):
    array = np.asarray(value, dtype=float)

    if (
        (shape is not None and array.shape != shape)
        or not np.all(np.isfinite(array))
    ):
        raise ValueError(
            f"{name} must be finite with shape {shape}."
        )

    return array.copy()


def _action(r, z, dt, h, theta2, theta3):
    blocks = split_three_momentum_blocks(z)

    return barycentric_action(
        r,
        *blocks,
        (np.arange(r.shape[0]) + 0.5) * dt,
        dt,
        cell_volume=h**6,
        theta2=theta2,
        theta3=theta3,
    )


def _diagnostics(
    state,
    targets,
    dt,
    h,
    theta2,
    theta3,
):
    """Evaluate diagnostics at the specified current angles."""
    rho = state["rho"]
    momentum = state["momentum"]

    midpoint = time_average(rho)

    centered = center_momentum_to_cells(
        momentum,
        rho.shape[1:],
    )

    continuity = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2,
        theta3,
    )

    marginals = terminal_marginal_residuals(
        rho[-1],
        targets,
        h,
    )

    density_link = state["r"] - midpoint
    momentum_link = state["z"] - centered

    action = _action(
        midpoint,
        centered,
        dt,
        h,
        theta2,
        theta3,
    )

    return {
        "kinetic_action": action,
        "barycentric_action": action,
        "auxiliary_action": _action(
            state["r"],
            state["z"],
            dt,
            h,
            theta2,
            theta3,
        ),
        "continuity_norm": continuity_residual_norm(
            continuity, dt, h
        ),
        "marginal_norm": marginal_residual_norm(
            marginals, h
        ),
        "density_link_norm": continuity_residual_norm(
            density_link, dt, h
        ),
        "momentum_link_norm": continuity_residual_norm(
            momentum_link, dt, h
        ),
        "feasibility_norm": combined_feasibility_norm(
            continuity,
            marginals,
            dt,
            h,
            density_link,
            momentum_link,
        ),
    }


# ============================================================
# MAIN SOLVER
# ============================================================


def solve_mmot(
    rho_initial,
    momentum_initial,
    phi_initial,
    psis_initial,
    target_marginals,
    dt,
    h,
    tau_rho,
    tau_m,
    tau_phi,
    inner_iterations,
    outer_iterations,
    invariant=True,
    theta2_initial=0.0,
    theta3_initial=0.0,
    tau_E=None,
    phi_previous_initial=None,
    psis_previous_initial=None,
    root_tolerance=1e-12,
    max_root_iter=60,
    cg_tolerance=1e-10,
    cg_max_iter=500,
    verbose=False,
    print_every=10,
    *,
    bootstrap_phi=True,
    r_initial=None,
    z_initial=None,
    eta_initial=None,
    xi_initial=None,
    eta_previous_initial=None,
    xi_previous_initial=None,
    rho_floor=0.0,
):
    """
    Alternate fixed inner blocks and complete angle updates.

    Bootstrap
    ---------
    Before the first primal step, when bootstrap_phi=True:

        phi0 = phi_seed
               + tau_phi * A_H1^{-1} K_theta(rho,m).

    This is exactly one continuity_dual_update.

    phi_initial=None selects a zero seed.
    The previous continuity dual is initialized to phi0.
    Marginal and auxiliary duals are not bootstrapped.

    Warm continuation
    -----------------
    Set bootstrap_phi=False and supply all returned state
    fields through their corresponding *_initial arguments,
    including previous duals and the current angles.

    Use the same rho_floor to continue the same constrained
    problem.

    Supplying phi_previous_initial with bootstrap_phi=True
    is rejected.

    Density floor
    -------------
    rho_floor constrains auxiliary interval density r only.

    Cold initialization:
        r = maximum(M_t rho, rho_floor).

    Explicit r_initial must satisfy:
        r_initial >= rho_floor.

    Supplied warm state is copied without clipping.
    Nodal rho, the initial Dirac, and terminal targets are
    unchanged.

    Diagnostics
    -----------
    Main diagnostics use the post-update angles.
    inner_* diagnostics use the preceding fixed angles.

    auxiliary_action evaluates J_theta(r,z).

    barycentric_action evaluates J_theta(M_t rho,C_h m);
    it may be infinite at infeasible split iterates.
    kinetic_action is its compatibility alias.

    The final state receives no additional inner steps at the
    final updated angles.

    Both iteration budgets are fixed.
    Histories contain scalar diagnostics only.
    """
    rho_floor = _validate_rho_floor(rho_floor)

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    for name, value in (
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

    for name, value in (
        ("dt", dt),
        ("h", h),
        ("tau_rho", tau_rho),
        ("tau_m", tau_m),
        ("tau_phi", tau_phi),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(
                f"{name} must be finite and positive."
            )

    if invariant and (
        tau_E is None
        or not np.isfinite(tau_E)
        or tau_E <= 0
    ):
        raise ValueError(
            "Positive finite tau_E is required "
            "in invariant mode."
        )

    if (
        bootstrap_phi
        and phi_previous_initial is not None
    ):
        raise ValueError(
            "Set bootstrap_phi=False when supplying "
            "phi_previous_initial."
        )

    theta2 = (
        float(theta2_initial)
        if invariant else 0.0
    )

    theta3 = (
        float(theta3_initial)
        if invariant else 0.0
    )

    if (
        not np.isfinite(theta2)
        or not np.isfinite(theta3)
    ):
        raise ValueError(
            "Angles must be finite."
        )

    start = perf_counter()

    # --------------------------------------------------------
    # Initial primal state
    # --------------------------------------------------------

    rho = _copy(
        rho_initial,
        "rho_initial",
    )

    if (
        rho.ndim != 7
        or rho.shape[0] < 2
        or min(rho.shape[1:]) < 2
        or np.any(rho < 0.0)
    ):
        raise ValueError(
            "rho_initial must be nonnegative with shape "
            "(Nt+1,) plus six axes of size at least two."
        )

    cell_shape = rho.shape[1:]
    nt = rho.shape[0] - 1
    scalar_shape = (nt,) + cell_shape
    vector_shape = scalar_shape + (6,)

    if not np.isclose(
        nt * dt,
        1.0,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            "Nt*dt must equal 1."
        )

    momentum = copy_momentum(
        momentum_initial
    )

    for axis, component in enumerate(momentum):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        if component.shape != (
            (nt,) + tuple(face_shape)
        ):
            raise ValueError(
                "Momentum has incompatible shape."
            )

    # --------------------------------------------------------
    # Targets and marginal duals
    # --------------------------------------------------------

    if len(target_marginals) != 3:
        raise ValueError(
            "Three target marginals are required."
        )

    targets = [
        _copy(
            target,
            f"target[{i}]",
            cell_shape[2*i:2*i+2],
        )
        for i, target in enumerate(target_marginals)
    ]

    if any(
        np.any(target < 0.0)
        for target in targets
    ):
        raise ValueError(
            "Targets must be nonnegative."
        )

    psis = copy_psis(psis_initial)

    previous_psis = copy_psis(
        psis
        if psis_previous_initial is None
        else psis_previous_initial
    )

    for i in range(3):
        if (
            psis[i].shape != targets[i].shape
            or previous_psis[i].shape != targets[i].shape
        ):
            raise ValueError(
                "Marginal dual shapes must match targets."
            )

    def initialize(value, default, name, expected_shape):
        return _copy(
            default if value is None else value,
            name,
            expected_shape,
        )

    # --------------------------------------------------------
    # Exactly one H1 continuity-dual bootstrap
    # --------------------------------------------------------

    phi = initialize(
        phi_initial,
        np.zeros(scalar_shape),
        "phi_initial",
        scalar_shape,
    )

    bootstrap_start = perf_counter()

    bootstrap_info = {
        "converged": True,
        "iterations": 0,
        "relative_residual": 0.0,
    }

    bootstrap_norm = 0.0

    if bootstrap_phi:
        (
            phi,
            _,
            bootstrap_increment,
            bootstrap_info,
        ) = continuity_dual_update(
            phi,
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

        bootstrap_norm = continuity_residual_norm(
            bootstrap_increment,
            dt,
            h,
        )

    bootstrap_time = (
        perf_counter() - bootstrap_start
        if bootstrap_phi else 0.0
    )

    phi_previous = initialize(
        phi_previous_initial,
        phi,
        "phi_previous_initial",
        scalar_shape,
    )

    # --------------------------------------------------------
    # Auxiliary state
    # --------------------------------------------------------

    r = initialize(
        r_initial,
        np.maximum(
            time_average(rho),
            rho_floor,
        ),
        "r_initial",
        scalar_shape,
    )

    if np.any(r < rho_floor):
        raise ValueError(
            "r_initial must be at least rho_floor."
        )

    if z_initial is None:
        z_initial = center_momentum_to_cells(
            momentum,
            cell_shape,
        )

    z = _copy(
        z_initial,
        "z_initial",
        vector_shape,
    )

    eta = initialize(
        eta_initial,
        np.zeros(scalar_shape),
        "eta_initial",
        scalar_shape,
    )

    xi = initialize(
        xi_initial,
        np.zeros(vector_shape),
        "xi_initial",
        vector_shape,
    )

    state = {
        "rho": rho,
        "momentum": momentum,
        "phi": phi,
        "phi_previous": phi_previous,
        "psis": psis,
        "psis_previous": previous_psis,
        "r": r,
        "z": z,
        "eta": eta,
        "xi": xi,
        "eta_previous": initialize(
            eta_previous_initial,
            eta,
            "eta_previous_initial",
            scalar_shape,
        ),
        "xi_previous": initialize(
            xi_previous_initial,
            xi,
            "xi_previous_initial",
            vector_shape,
        ),
    }

    # --------------------------------------------------------
    # Scalar history
    # --------------------------------------------------------

    diagnostic_keys = (
        "kinetic_action",
        "barycentric_action",
        "auxiliary_action",
        "continuity_norm",
        "marginal_norm",
        "density_link_norm",
        "momentum_link_norm",
        "feasibility_norm",
    )

    derivative_keys = (
        "action_derivative2",
        "action_derivative3",
        "continuity_derivative2",
        "continuity_derivative3",
    )

    history_keys = (
        (
            "outer_iteration",
            "theta2_before",
            "theta3_before",
            "theta2",
            "theta3",
            "angle2_degrees",
            "angle3_degrees",
            "skew_signal2",
            "skew_signal3",
            "delta_theta2",
            "delta_theta3",
            "theta_increment_norm",
            "state_increment_norm",
            "outer_increment_norm",
            "inner_increment_norm",
            "inner_barycentric_action",
            "inner_auxiliary_action",
            "inner_feasibility_norm",
        )
        + derivative_keys
        + (
            "inner_time",
            "skew_time",
            "outer_time",
        )
        + diagnostic_keys
    )

    history = {
        key: []
        for key in history_keys
    }
    inner_step_history = []

    # --------------------------------------------------------
    # Fixed outer budget
    # --------------------------------------------------------

    for iteration in range(
        1,
        outer_iterations + 1,
    ):
        outer_start = perf_counter()

        before = state
        theta_before = (theta2, theta3)

        # Full warm state is passed to every inner block.
        inner_start = perf_counter()

        inner_result, one_block_inner_history = solve_inner(
            **{
                key + "_initial": state[key]
                for key in STATE_KEYS
            },
            target_marginals=targets,
            dt=dt,
            h=h,
            theta2=theta2,
            theta3=theta3,
            tau_rho=tau_rho,
            tau_m=tau_m,
            tau_phi=tau_phi,
            inner_iterations=inner_iterations,
            root_tolerance=root_tolerance,
            max_root_iter=max_root_iter,
            cg_tolerance=cg_tolerance,
            cg_max_iter=cg_max_iter,
            rho_floor=rho_floor,
        )
        inner_step_history.append(one_block_inner_history)

        inner_time = (
            perf_counter() - inner_start
        )

        state = {
            key: inner_result[key]
            for key in STATE_KEYS
        }

        # ----------------------------------------------------
        # Full split-state increment
        # ----------------------------------------------------

        base_increment = product_increment_norm(
            before["rho"],
            before["momentum"],
            before["phi"],
            before["psis"],
            state["rho"],
            state["momentum"],
            state["phi"],
            state["psis"],
            dt,
            h,
        )

        auxiliary_squared = (
            dt
            * h**6
            * sum(
                np.sum(
                    (state[key] - before[key])**2
                )
                for key in (
                    "r",
                    "z",
                    "eta",
                    "xi",
                )
            )
        )

        state_increment = float(
            np.sqrt(
                base_increment**2
                + auxiliary_squared
            )
        )

        # ----------------------------------------------------
        # Complete angle update
        # ----------------------------------------------------

        skew_start = perf_counter()

        if invariant:
            (
                theta2,
                theta3,
                skew_diagnostics,
            ) = update_skew_parameters(
                state["rho"],
                state["phi"],
                theta2,
                theta3,
                dt,
                h,
                tau_E,
                r=state["r"],
                z=state["z"],
            )
        else:
            skew_diagnostics = {
                key: 0.0
                for key in (
                    "signal2",
                    "signal3",
                    "delta_theta2",
                    "delta_theta3",
                    "theta_increment_norm",
                ) + derivative_keys
            }

        skew_time = (
            perf_counter() - skew_start
        )

        # ----------------------------------------------------
        # Diagnostics at the updated angles
        # ----------------------------------------------------

        post = _diagnostics(
            state,
            targets,
            dt,
            h,
            theta2,
            theta3,
        )

        angle2, angle3 = skew_angles_degrees(
            theta2,
            theta3,
        )

        outer_increment = float(
            np.hypot(
                state_increment,
                skew_diagnostics[
                    "theta_increment_norm"
                ],
            )
        )

        row = {
            "outer_iteration": iteration,
            "theta2_before": theta_before[0],
            "theta3_before": theta_before[1],
            "theta2": theta2,
            "theta3": theta3,
            "angle2_degrees": angle2,
            "angle3_degrees": angle3,
            "skew_signal2": skew_diagnostics["signal2"],
            "skew_signal3": skew_diagnostics["signal3"],
            "delta_theta2": skew_diagnostics["delta_theta2"],
            "delta_theta3": skew_diagnostics["delta_theta3"],
            "theta_increment_norm": skew_diagnostics[
                "theta_increment_norm"
            ],
            "state_increment_norm": state_increment,
            "outer_increment_norm": outer_increment,
            "inner_increment_norm": inner_result[
                "increment_norm"
            ],
            "inner_barycentric_action": inner_result[
                "barycentric_action"
            ],
            "inner_auxiliary_action": inner_result[
                "auxiliary_action"
            ],
            "inner_feasibility_norm": inner_result[
                "feasibility_norm"
            ],
            "inner_time": inner_time,
            "skew_time": skew_time,
            "outer_time": (
                perf_counter() - outer_start
            ),
            **post,
        }

        for key in derivative_keys:
            row[key] = skew_diagnostics[key]

        for key in history:
            history[key].append(
                int(row[key])
                if key == "outer_iteration"
                else float(row[key])
            )

        if verbose and (
            iteration == 1
            or iteration % print_every == 0
            or iteration == outer_iterations
        ):
            print(
                f"outer {iteration:5d} | "
                f"angles ({angle2:.3f}, {angle3:.3f}) deg | "
                f"action {post['barycentric_action']:.4e} | "
                f"feas {post['feasibility_norm']:.4e} | "
                f"outer inc {outer_increment:.4e}"
            )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    result = dict(state)

    result.update(
        {
            key: values[-1]
            for key, values in history.items()
            if key not in (
                "inner_time",
                "skew_time",
                "outer_time",
                "outer_iteration",
            )
        }
    )

    result.update(
        rho_floor=rho_floor,
        invariant=bool(invariant),
        inner_iterations=int(inner_iterations),
        outer_iterations=int(outer_iterations),
        total_inner_iterations=int(
            inner_iterations * outer_iterations
        ),
        total_time=float(
            perf_counter() - start
        ),
        bootstrap_phi=bool(bootstrap_phi),
        bootstrap_time=float(bootstrap_time),
        bootstrap_cg=bootstrap_info,
        bootstrap_increment_norm=float(
            bootstrap_norm
        ),
        bootstrap_h1_solves=int(
            bool(bootstrap_phi)
        ),
        inner_step_history=inner_step_history,
    )

    return result, history
