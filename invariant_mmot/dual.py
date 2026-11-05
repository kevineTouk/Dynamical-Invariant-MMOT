import numpy as np

from invariant_mmot.differential_operators import (
    gradient_cell_to_faces,
    divergence_faces_to_cells,
)
from invariant_mmot.averaging_operators import (
    time_average,
    center_momentum_to_cells,
)
from invariant_mmot.continuity import (
    continuity_residual,
)
from invariant_mmot.marginals import (
    terminal_marginal_residuals,
)


# ============================================================
# TEMPORAL PART OF THE H1 OPERATOR
# ============================================================


def dual_time_gradient(phi, dt):
    """
    Temporal gradient of an interval-defined dual field.

    Input shape:
        (Nt,) + cell_shape.

    Output shape:
        (Nt-1,) + cell_shape.
    """
    phi = np.asarray(phi, dtype=float)

    if dt <= 0:
        raise ValueError(
            "dt must be positive."
        )

    if phi.shape[0] < 2:
        return np.zeros(
            (0,) + phi.shape[1:],
            dtype=float,
        )

    return np.diff(phi, axis=0) / dt


def dual_time_gradient_adjoint(v, Nt, dt):
    """Euclidean adjoint of dual_time_gradient."""
    v = np.asarray(v, dtype=float)

    if dt <= 0:
        raise ValueError(
            "dt must be positive."
        )

    if Nt < 1:
        raise ValueError(
            "Nt must be at least 1."
        )

    if v.shape[0] != max(Nt - 1, 0):
        raise ValueError(
            "v has incompatible time dimension."
        )

    adj = np.zeros(
        (Nt,) + v.shape[1:],
        dtype=float,
    )

    if Nt == 1:
        return adj

    adj[0] = -v[0] / dt

    if Nt > 2:
        adj[1:-1] = (
            v[:-1] - v[1:]
        ) / dt

    adj[-1] = v[-1] / dt

    return adj


# ============================================================
# DISCRETE H1 RIESZ OPERATOR
# ============================================================


def apply_h1_operator(phi, dt, h):
    """
    Apply

        A_H1 = I + G_t^* G_t + G_x^* G_x.

    Spatially, G_x^* = -D_h, hence

        A_H1 phi
        = phi + G_t^* G_t phi - D_h G_h phi.

    The spatial boundary convention is inherited from the
    interior-face differential operators.
    """
    phi = np.asarray(phi, dtype=float)

    if dt <= 0:
        raise ValueError(
            "dt must be positive."
        )

    if h <= 0:
        raise ValueError(
            "h must be positive."
        )

    Nt = phi.shape[0]
    cell_shape = phi.shape[1:]

    if len(cell_shape) != 6:
        raise ValueError(
            "phi must live on a 6D spatial grid."
        )

    result = phi.copy()

    grad_t = dual_time_gradient(
        phi,
        dt,
    )

    result += dual_time_gradient_adjoint(
        grad_t,
        Nt,
        dt,
    )

    for k in range(Nt):
        grad_x = gradient_cell_to_faces(
            phi[k],
            h,
        )

        result[k] -= divergence_faces_to_cells(
            grad_x,
            cell_shape,
            h,
        )

    return result


# ============================================================
# H1 LINEAR SOLVER
# ============================================================


def h1_inner_product(u, v):
    """Standard Euclidean array inner product."""
    return float(
        np.sum(
            np.asarray(u) * np.asarray(v)
        )
    )


def solve_h1_increment(
    residual,
    tau_phi,
    dt,
    h,
    tolerance=1e-10,
    max_iter=500,
):
    """
    Solve

        A_H1 delta_phi = tau_phi * residual

    by matrix-free conjugate gradients.

    The existing relative-tolerance stopping rule is retained.
    max_iter bounds this linear solve; it does not set the
    number of outer or primal-dual iterations.
    """
    residual = np.asarray(
        residual,
        dtype=float,
    )

    if tau_phi <= 0:
        raise ValueError(
            "tau_phi must be positive."
        )

    if tolerance <= 0:
        raise ValueError(
            "tolerance must be positive."
        )

    if max_iter < 1:
        raise ValueError(
            "max_iter must be at least 1."
        )

    rhs = tau_phi * residual

    x = np.zeros_like(
        rhs,
        dtype=float,
    )

    r = rhs.copy()
    p = r.copy()

    rr_old = h1_inner_product(r, r)
    rhs_norm = np.sqrt(rr_old)

    if rhs_norm == 0.0:
        return (
            x,
            {
                "converged": True,
                "iterations": 0,
                "relative_residual": 0.0,
            },
        )

    converged = False
    relative_residual = 1.0
    iteration_count = 0

    for iteration in range(1, max_iter + 1):
        Ap = apply_h1_operator(
            p,
            dt,
            h,
        )

        denominator = h1_inner_product(
            p,
            Ap,
        )

        if denominator <= 0.0:
            raise RuntimeError(
                "The discrete H1 operator "
                "is not positive definite."
            )

        alpha = rr_old / denominator

        x += alpha * p
        r -= alpha * Ap

        rr_new = h1_inner_product(r, r)

        relative_residual = (
            np.sqrt(rr_new) / rhs_norm
        )

        iteration_count = iteration

        if relative_residual <= tolerance:
            converged = True
            break

        beta = rr_new / rr_old

        p = r + beta * p
        rr_old = rr_new

    return (
        x,
        {
            "converged": converged,
            "iterations": iteration_count,
            "relative_residual": relative_residual,
        },
    )


# ============================================================
# TERMINAL MARGINAL DUAL UPDATE
# ============================================================


def marginal_dual_update(
    psis,
    rho_terminal,
    target_marginals,
    h,
    tau_phi,
):
    """
    Update only the terminal marginal duals:

        psi_i_new
        = psi_i + tau_phi * (T_i rho_terminal - mu_i).

    No full terminal coupling is prescribed.
    No separate tau_psi is introduced.
    """
    if len(psis) != 3:
        raise ValueError(
            "psis must contain exactly three dual variables."
        )

    if tau_phi <= 0:
        raise ValueError(
            "tau_phi must be positive."
        )

    residuals = terminal_marginal_residuals(
        rho_terminal,
        target_marginals,
        h,
    )

    psis_new = []

    for i in range(3):
        psi = np.asarray(
            psis[i],
            dtype=float,
        )

        if psi.shape != residuals[i].shape:
            raise ValueError(
                f"psi {i} has shape {psi.shape}, "
                "but the corresponding residual has "
                f"shape {residuals[i].shape}."
            )

        psis_new.append(
            psi + tau_phi * residuals[i]
        )

    return psis_new, residuals


# ============================================================
# CONTINUITY DUAL UPDATE
# ============================================================


def continuity_dual_update(
    phi,
    rho,
    momentum,
    dt,
    h,
    theta2,
    theta3,
    tau_phi,
    cg_tolerance=1e-10,
    cg_max_iter=500,
):
    """
    Compute the continuity residual

        R = D_t rho + D_h(m + rho_faces * (Ax)_faces),

    solve

        A_H1 delta_phi = tau_phi * R,

    and return phi + delta_phi.

    Returns
    -------
    phi_new, residual, delta_phi, info
    """
    phi = np.asarray(
        phi,
        dtype=float,
    )

    residual = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2,
        theta3,
    )

    if phi.shape != residual.shape:
        raise ValueError(
            "phi and the continuity residual "
            "must have the same shape."
        )

    delta_phi, info = solve_h1_increment(
        residual,
        tau_phi,
        dt,
        h,
        tolerance=cg_tolerance,
        max_iter=cg_max_iter,
    )

    phi_new = phi + delta_phi

    return (
        phi_new,
        residual,
        delta_phi,
        info,
    )


# ============================================================
# AUXILIARY CONSTRAINT DUAL UPDATES
# ============================================================


def auxiliary_dual_update(
    eta,
    xi,
    rho,
    momentum,
    r,
    z,
    tau_phi,
):
    """
    Dual ascent for the auxiliary constraints

        r - M_t rho = 0,
        z - C_h m = 0.

    The signs match the split Lagrangian in primal.py:

        + <eta, r - M_t rho>
        + <xi, z - C_h m>.

    Therefore

        eta_new = eta + tau_phi * (r - M_t rho),
        xi_new  = xi  + tau_phi * (z - C_h m).

    Shapes
    ------
    rho:
        (Nt+1,) + cell_shape.

    eta, r:
        (Nt,) + cell_shape.

    xi, z:
        (Nt,) + cell_shape + (6,).

    momentum:
        Six face-centered arrays with leading dimension Nt.

    Returns
    -------
    eta_new,
    xi_new,
    density_residual,
    momentum_residual.

    Notes
    -----
    This uses the already validated C_h operator and its
    half-weight boundary reconstruction.

    rho, momentum, r and z are the updated, non-extrapolated
    primal variables. All arrays are left unchanged.
    """
    if (
        not np.isfinite(tau_phi)
        or tau_phi <= 0
    ):
        raise ValueError(
            "tau_phi must be finite and positive."
        )

    rho = np.asarray(
        rho,
        dtype=float,
    )

    if (
        rho.ndim != 7
        or rho.shape[0] < 2
        or min(rho.shape[1:]) < 2
    ):
        raise ValueError(
            "rho must have shape (Nt+1,) plus six "
            "spatial axes of size at least two."
        )

    scalar_shape = (
        rho.shape[0] - 1,
    ) + rho.shape[1:]

    vector_shape = (
        scalar_shape + (6,)
    )

    arrays = []

    for name, value, shape in (
        ("eta", eta, scalar_shape),
        ("xi", xi, vector_shape),
        ("r", r, scalar_shape),
        ("z", z, vector_shape),
    ):
        value = np.asarray(
            value,
            dtype=float,
        )

        if (
            value.shape != shape
            or not np.all(np.isfinite(value))
        ):
            raise ValueError(
                f"{name} must be finite "
                f"with shape {shape}."
            )

        arrays.append(value)

    eta, xi, r, z = arrays

    if not np.all(np.isfinite(rho)):
        raise ValueError(
            "rho must be finite."
        )

    centered = center_momentum_to_cells(
        momentum,
        rho.shape[1:],
    )

    if not np.all(np.isfinite(centered)):
        raise ValueError(
            "Collocated momentum must be finite."
        )

    density_residual = (
        r - time_average(rho)
    )

    momentum_residual = (
        z - centered
    )

    eta_new = (
        eta + tau_phi * density_residual
    )

    xi_new = (
        xi + tau_phi * momentum_residual
    )

    return (
        eta_new,
        xi_new,
        density_residual,
        momentum_residual,
    )


# ============================================================
# COMPLETE SPLIT DUAL UPDATE
# ============================================================


def dual_update(
    phi,
    psis,
    rho,
    momentum,
    target_marginals,
    dt,
    h,
    theta2,
    theta3,
    tau_phi,
    cg_tolerance=1e-10,
    cg_max_iter=500,
    *,
    eta,
    xi,
    r,
    z,
):
    """
    Perform one complete split dual update.

    Continuity:
        A_H1 delta_phi = tau_phi * K_theta(rho,m),
        phi_new = phi + delta_phi.

    Terminal marginals:
        psi_i_new
        = psi_i + tau_phi * (T_i rho[-1] - mu_i).

    Auxiliary density constraint:
        eta_new
        = eta + tau_phi * (r - M_t rho).

    Auxiliary momentum constraint:
        xi_new
        = xi + tau_phi * (z - C_h m).

    All four dual blocks share tau_phi.

    rho, momentum, r and z must be the updated,
    non-extrapolated primal variables.

    The caller stores previous dual iterates for the dual
    extrapolation performed in primal.py.

    Returns
    -------
    phi_new,
    psis_new,
    eta_new,
    xi_new,
    diagnostics.

    This five-output interface requires an updated inner_solver.
    """
    (
        eta_new,
        xi_new,
        density_link,
        momentum_link,
    ) = auxiliary_dual_update(
        eta,
        xi,
        rho,
        momentum,
        r,
        z,
        tau_phi,
    )

    (
        phi_new,
        continuity,
        delta_phi,
        cg_info,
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

    (
        psis_new,
        marginal_residuals,
    ) = marginal_dual_update(
        psis,
        np.asarray(rho)[-1],
        target_marginals,
        h,
        tau_phi,
    )

    diagnostics = {
        "continuity_residual": continuity,
        "marginal_residuals": marginal_residuals,
        "density_link_residual": density_link,
        "momentum_link_residual": momentum_link,
        "delta_phi": delta_phi,
        "cg": cg_info,
    }

    return (
        phi_new,
        psis_new,
        eta_new,
        xi_new,
        diagnostics,
    )