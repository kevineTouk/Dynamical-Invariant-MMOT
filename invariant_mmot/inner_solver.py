"""
Fixed-theta split primal-dual solver.

Primal variables:
    rho, momentum, r, z.

Dual variables:
    phi, psis, eta, xi.

Auxiliary constraints:
    r = M_t rho,
    z = C_h momentum.

rho_floor constrains auxiliary r only.
Histories contain scalar diagnostics only.
"""

import numpy as np

from invariant_mmot.primal import primal_update
from invariant_mmot.dual import dual_update
from invariant_mmot.diagnostics import product_increment_norm
from invariant_mmot.averaging_operators import (
    time_average,
    center_momentum_to_cells,
    split_three_momentum_blocks,
)
from invariant_mmot.barycentric_action import barycentric_action


# ============================================================
# VALIDATION AND COPYING
# ============================================================


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )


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


def _copy_array(value, name, shape=None):
    value = np.asarray(value, dtype=float)

    if shape is not None and value.shape != shape:
        raise ValueError(
            f"{name} has shape {value.shape}; "
            f"expected {shape}."
        )

    if not np.all(np.isfinite(value)):
        raise ValueError(
            f"{name} must be finite."
        )

    return value.copy()


def copy_momentum(momentum):
    """Copy the six staggered momentum components."""
    if len(momentum) != 6:
        raise ValueError(
            "momentum must contain six components."
        )

    return [
        _copy_array(component, f"momentum[{axis}]")
        for axis, component in enumerate(momentum)
    ]


def copy_psis(psis):
    """Copy the three terminal marginal duals."""
    if len(psis) != 3:
        raise ValueError(
            "psis must contain three components."
        )

    return [
        _copy_array(psi, f"psis[{i}]")
        for i, psi in enumerate(psis)
    ]


# ============================================================
# FEASIBILITY NORMS
# ============================================================


def continuity_residual_norm(residual, dt, h):
    """
    Space-time L2 norm with weight dt*h**6.

    Also applies to collocated vector residuals.
    """
    _positive(dt, "dt")
    _positive(h, "h")

    residual = np.asarray(residual, dtype=float)

    return float(
        np.sqrt(
            dt * h**6 * np.sum(residual**2)
        )
    )


def marginal_residual_norm(residuals, h):
    """Combined terminal marginal L2 norm with weight h**2."""
    _positive(h, "h")

    if len(residuals) != 3:
        raise ValueError(
            "Three marginal residuals are required."
        )

    return float(
        np.sqrt(
            h**2
            * sum(
                np.sum(
                    np.asarray(residual, dtype=float)**2
                )
                for residual in residuals
            )
        )
    )


def combined_feasibility_norm(
    continuity_residual,
    marginal_residuals,
    dt,
    h,
    density_link_residual=None,
    momentum_link_residual=None,
):
    """Combine continuity, marginal, and auxiliary residuals."""
    squared = continuity_residual_norm(
        continuity_residual, dt, h
    )**2

    squared += marginal_residual_norm(
        marginal_residuals, h
    )**2

    for residual in (
        density_link_residual,
        momentum_link_residual,
    ):
        if residual is not None:
            squared += continuity_residual_norm(
                residual, dt, h
            )**2

    return float(np.sqrt(squared))


# ============================================================
# BARYCENTRIC ACTION
# ============================================================


def _action(r, z, dt, h, theta2, theta3):
    """Evaluate the action on collocated interval variables."""
    blocks = split_three_momentum_blocks(z)

    times = (
        np.arange(r.shape[0]) + 0.5
    ) * dt

    return barycentric_action(
        rho=r,
        m1=blocks[0],
        m2=blocks[1],
        m3=blocks[2],
        times=times,
        dt=dt,
        cell_volume=h**6,
        theta2=theta2,
        theta3=theta3,
    )


# ============================================================
# ONE SPLIT INNER ITERATION
# ============================================================


def inner_iteration(
    rho,
    momentum,
    phi,
    phi_previous,
    psis,
    psis_previous,
    target_marginals,
    dt,
    h,
    theta2,
    theta3,
    tau_rho,
    tau_m,
    tau_phi,
    root_tolerance=1e-12,
    max_root_iter=60,
    cg_tolerance=1e-10,
    cg_max_iter=500,
    *,
    r,
    z,
    eta,
    eta_previous,
    xi,
    xi_previous,
    rho_floor=0.0,
):
    """
    Perform one complete split primal-dual iteration.

    The auxiliary proximal update enforces r_new >= rho_floor.
    Nodal density remains nonnegative with its initial value fixed.

    No input array is mutated.
    """
    rho_floor = _validate_rho_floor(rho_floor)

    (
        rho_new,
        momentum_new,
        r_new,
        z_new,
        phi_bar,
        psis_bar,
    ) = primal_update(
        rho,
        momentum,
        phi,
        phi_previous,
        psis,
        psis_previous,
        dt,
        h,
        theta2,
        theta3,
        tau_rho,
        tau_m,
        max_root_iter=max_root_iter,
        root_tolerance=root_tolerance,
        r_old=r,
        z_old=z,
        eta=eta,
        eta_previous=eta_previous,
        xi=xi,
        xi_previous=xi_previous,
        rho_floor=rho_floor,
    )

    (
        phi_new,
        psis_new,
        eta_new,
        xi_new,
        dual_diagnostics,
    ) = dual_update(
        phi,
        psis,
        rho_new,
        momentum_new,
        target_marginals,
        dt,
        h,
        theta2,
        theta3,
        tau_phi,
        cg_tolerance=cg_tolerance,
        cg_max_iter=cg_max_iter,
        eta=eta,
        xi=xi,
        r=r_new,
        z=z_new,
    )

    base_increment = product_increment_norm(
        rho,
        momentum,
        phi,
        psis,
        rho_new,
        momentum_new,
        phi_new,
        psis_new,
        dt,
        h,
    )

    extra_squared = (
        dt
        * h**6
        * sum(
            np.sum(
                (new - np.asarray(old))**2
            )
            for new, old in (
                (r_new, r),
                (z_new, z),
                (eta_new, eta),
                (xi_new, xi),
            )
        )
    )

    increment_norm = float(
        np.sqrt(
            base_increment**2 + extra_squared
        )
    )

    continuity = dual_diagnostics[
        "continuity_residual"
    ]
    marginals = dual_diagnostics[
        "marginal_residuals"
    ]
    density_link = dual_diagnostics[
        "density_link_residual"
    ]
    momentum_link = dual_diagnostics[
        "momentum_link_residual"
    ]

    auxiliary_action = _action(
        r_new,
        z_new,
        dt,
        h,
        theta2,
        theta3,
    )

    physical_r = time_average(rho_new)
    physical_z = center_momentum_to_cells(
        momentum_new,
        rho_new.shape[1:],
    )

    physical_action = _action(
        physical_r,
        physical_z,
        dt,
        h,
        theta2,
        theta3,
    )

    state = {
        "rho": rho_new,
        "momentum": momentum_new,
        "r": r_new,
        "z": z_new,
        "phi": phi_new,
        "phi_previous": _copy_array(phi, "phi"),
        "psis": psis_new,
        "psis_previous": copy_psis(psis),
        "eta": eta_new,
        "eta_previous": _copy_array(eta, "eta"),
        "xi": xi_new,
        "xi_previous": _copy_array(xi, "xi"),
    }

    diagnostics = {
        "increment_norm": increment_norm,
        "kinetic_action": physical_action,
        "barycentric_action": physical_action,
        "auxiliary_action": auxiliary_action,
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
        "continuity_residual": continuity,
        "marginal_residuals": marginals,
        "density_link_residual": density_link,
        "momentum_link_residual": momentum_link,
        "phi_bar": phi_bar,
        "psis_bar": psis_bar,
        "delta_phi": dual_diagnostics["delta_phi"],
        "cg": dual_diagnostics["cg"],
    }

    return state, diagnostics


# ============================================================
# FIXED-THETA INNER SOLVER
# ============================================================


def solve_inner(
    rho_initial,
    momentum_initial,
    phi_initial,
    psis_initial,
    target_marginals,
    dt,
    h,
    theta2,
    theta3,
    tau_rho,
    tau_m,
    tau_phi,
    inner_iterations,
    phi_previous_initial=None,
    psis_previous_initial=None,
    root_tolerance=1e-12,
    max_root_iter=60,
    cg_tolerance=1e-10,
    cg_max_iter=500,
    *,
    r_initial=None,
    z_initial=None,
    eta_initial=None,
    xi_initial=None,
    eta_previous_initial=None,
    xi_previous_initial=None,
    rho_floor=0.0,
):
    """
    Execute exactly inner_iterations steps at fixed theta.

    Cold-start defaults:
        r = maximum(M_t rho, rho_floor),
        z = C_h momentum,
        eta = 0,
        xi = 0.

    Previous duals default to their current values.

    For exact continuation, pass all returned state variables
    through their corresponding *_initial arguments and use
    the same rho_floor.

    Explicit r_initial must satisfy r_initial >= rho_floor.
    It is copied without clipping.

    rho_floor constrains auxiliary interval density only.
    Nodal rho, the initial Dirac, and terminal targets are unchanged.

    auxiliary_action evaluates J_theta(r,z).
    barycentric_action evaluates J_theta(M_t rho,C_h momentum);
    it can be infinite before the auxiliary constraints hold.
    kinetic_action is a compatibility alias for barycentric_action.

    No diagnostic triggers early stopping.
    Histories contain scalar diagnostics only.
    """
    if (
        not isinstance(
            inner_iterations,
            (int, np.integer),
        )
        or inner_iterations < 1
    ):
        raise ValueError(
            "inner_iterations must be a positive integer."
        )

    for name, value in (
        ("dt", dt),
        ("h", h),
        ("tau_rho", tau_rho),
        ("tau_m", tau_m),
        ("tau_phi", tau_phi),
    ):
        _positive(value, name)

    rho_floor = _validate_rho_floor(rho_floor)

    rho = _copy_array(
        rho_initial,
        "rho_initial",
    )

    if (
        rho.ndim != 7
        or rho.shape[0] < 2
        or min(rho.shape[1:]) < 2
    ):
        raise ValueError(
            "rho_initial must have shape (Nt+1,) plus six "
            "spatial axes of size at least two."
        )

    if np.any(rho < 0.0):
        raise ValueError(
            "rho_initial must be nonnegative."
        )

    nt = rho.shape[0] - 1
    cell_shape = rho.shape[1:]
    scalar_shape = (nt,) + cell_shape
    vector_shape = scalar_shape + (6,)

    if not np.isclose(
        nt * dt,
        1.0,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            "The time grid must cover [0,1]: Nt*dt=1."
        )

    momentum = copy_momentum(momentum_initial)

    for axis, component in enumerate(momentum):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        if component.shape != (
            (nt,) + tuple(face_shape)
        ):
            raise ValueError(
                f"momentum_initial[{axis}] "
                "has incompatible shape."
            )

    phi = _copy_array(
        phi_initial,
        "phi_initial",
        scalar_shape,
    )

    psis = copy_psis(psis_initial)

    if len(target_marginals) != 3:
        raise ValueError(
            "Three target marginals are required."
        )

    targets = []

    for i in range(3):
        marginal_shape = cell_shape[
            2*i:2*i+2
        ]

        if psis[i].shape != marginal_shape:
            raise ValueError(
                f"psis_initial[{i}] "
                "has incompatible shape."
            )

        target = _copy_array(
            target_marginals[i],
            f"target_marginals[{i}]",
            marginal_shape,
        )

        if np.any(target < 0.0):
            raise ValueError(
                "Target marginal densities "
                "must be nonnegative."
            )

        targets.append(target)

    def initialize(value, default, name, expected_shape):
        return _copy_array(
            default if value is None else value,
            name,
            expected_shape,
        )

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

    z = _copy_array(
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

    previous_psis = copy_psis(
        psis
        if psis_previous_initial is None
        else psis_previous_initial
    )

    for i in range(3):
        if previous_psis[i].shape != psis[i].shape:
            raise ValueError(
                "psis_previous_initial "
                "has incompatible shapes."
            )

    state = {
        "rho": rho,
        "momentum": momentum,
        "phi": phi,
        "psis": psis,
        "r": r,
        "z": z,
        "eta": eta,
        "xi": xi,
        "phi_previous": initialize(
            phi_previous_initial,
            phi,
            "phi_previous_initial",
            scalar_shape,
        ),
        "psis_previous": previous_psis,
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

    scalar_keys = (
        "increment_norm",
        "kinetic_action",
        "barycentric_action",
        "auxiliary_action",
        "continuity_norm",
        "marginal_norm",
        "density_link_norm",
        "momentum_link_norm",
        "feasibility_norm",
    )

    history = {
        key: []
        for key in (
            ("iteration",)
            + scalar_keys
            + (
                "cg_iterations",
                "cg_relative_residual",
                "cg_converged",
            )
        )
    }

    # Fixed budget: no convergence-based break.
    for iteration in range(
        1,
        inner_iterations + 1,
    ):
        state, diagnostics = inner_iteration(
            **state,
            target_marginals=targets,
            dt=dt,
            h=h,
            theta2=theta2,
            theta3=theta3,
            tau_rho=tau_rho,
            tau_m=tau_m,
            tau_phi=tau_phi,
            root_tolerance=root_tolerance,
            max_root_iter=max_root_iter,
            cg_tolerance=cg_tolerance,
            cg_max_iter=cg_max_iter,
            rho_floor=rho_floor,
        )

        history["iteration"].append(iteration)

        for key in scalar_keys:
            history[key].append(
                float(diagnostics[key])
            )

        history["cg_iterations"].append(
            int(diagnostics["cg"]["iterations"])
        )

        history["cg_relative_residual"].append(
            float(
                diagnostics["cg"]["relative_residual"]
            )
        )

        history["cg_converged"].append(
            bool(diagnostics["cg"]["converged"])
        )

    result = dict(state)

    result.update(
        {
            key: float(diagnostics[key])
            for key in scalar_keys
        }
    )

    result.update(
        theta2=float(theta2),
        theta3=float(theta3),
        iterations=int(inner_iterations),
        rho_floor=rho_floor,
    )

    return result, history