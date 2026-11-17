"""
Primal components for invariant barycentric multi-marginal transport.

Auxiliary constraints:
    r = M_t rho,
    z = C_h m.

The optional rho_floor constrains only auxiliary density r.
Nodal density rho remains nonnegative, and rho[0] stays fixed.

rho_floor=0 retains the unregularized closed-perspective proximal map.
A positive rho_floor defines the corresponding constrained discrete problem.
"""

import numpy as np

from invariant_mmot.averaging_operators import (
    time_average_adjoint,
    center_momentum_adjoint,
)
from invariant_mmot.continuity_adjoint import continuity_adjoint
from invariant_mmot.geometry import rotate_three_blocks
from invariant_mmot.marginals import marginal_l2_adjoint


# ============================================================
# VALIDATION
# ============================================================


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )


def _validate_rho_floor(value):
    """Return a finite nonnegative scalar auxiliary-density floor."""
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


def _array(value, name, shape=None):
    value = np.asarray(value, dtype=float)

    if shape is not None and value.shape != shape:
        raise ValueError(
            f"{name} has shape {value.shape}; "
            f"expected {shape}."
        )

    if not np.all(np.isfinite(value)):
        raise ValueError(
            f"{name} must contain finite values."
        )

    return value


# ============================================================
# DUAL EXTRAPOLATION
# ============================================================


def extrapolate_phi(phi, phi_previous):
    """Return 2*phi - phi_previous."""
    phi = _array(phi, "phi")

    previous = _array(
        phi_previous,
        "phi_previous",
        phi.shape,
    )

    return 2.0 * phi - previous


def extrapolate_marginal_duals(psis, psis_previous):
    """Extrapolate the three terminal marginal duals."""
    if len(psis) != 3 or len(psis_previous) != 3:
        raise ValueError(
            "Exactly three current and previous "
            "marginal duals are required."
        )

    return [
        extrapolate_phi(current, previous)
        for current, previous in zip(
            psis,
            psis_previous,
        )
    ]


# ============================================================
# BARYCENTRIC SCALAR DENSITY SOLVE
# ============================================================


def solve_density_scalar(
    rho_old,
    q_squared,
    a,
    tau_rho,
    tau_m,
    max_iter=60,
    tolerance=1e-12,
    *,
    rho_floor=0.0,
):
    """
    Solve the constrained barycentric density equation.

        F(r)
        =
        r - rho_old
        - tau_rho * (
            a + B / (3 * (r + 2*tau_m/3)**2)
        ).

    q_squared denotes

        B = sum_i |b_i - mean(b)|**2,

    rather than the full squared momentum norm.

    The solution satisfies

        r >= rho_floor,
        F(r) = 0 if r > rho_floor,
        F(rho_floor) >= 0 if r = rho_floor.

    rho_floor is an absolute density constraint, not a
    denominator offset.

    rho_old may be negative because it can be a dual-shifted
    proximal input.

    max_iter is a fixed bisection count. tolerance checks the
    final absolute bracket width without early stopping.
    """
    old = _array(rho_old, "rho_old")

    B = _array(
        q_squared,
        "q_squared",
        old.shape,
    )

    a = _array(
        a,
        "a",
        old.shape,
    )

    _positive(tau_rho, "tau_rho")
    _positive(tau_m, "tau_m")
    _positive(tolerance, "tolerance")

    if (
        not isinstance(max_iter, (int, np.integer))
        or max_iter < 1
    ):
        raise ValueError(
            "max_iter must be a positive integer."
        )

    if np.any(B < 0.0):
        raise ValueError(
            "q_squared must be nonnegative."
        )

    rho_floor = _validate_rho_floor(rho_floor)

    s = old + tau_rho * a
    c = 2.0 * tau_m / 3.0

    correction = (
        tau_rho
        * B
        / (3.0 * (rho_floor + c)**2)
    )

    # F(rho_floor) < 0 precisely when the minimizer is interior.
    active = (
        rho_floor - s - correction < 0.0
    )

    lower = np.maximum(s, rho_floor)

    # For r >= rho_floor, the nonlinear correction is bounded
    # above by correction.
    upper = lower + correction

    if not np.all(np.isfinite(upper)):
        raise ValueError(
            "Density bracket overflowed."
        )

    for _ in range(max_iter):
        middle = (
            lower + 0.5 * (upper - lower)
        )

        residual = (
            middle
            - s
            - tau_rho * B
            / (3.0 * (middle + c)**2)
        )

        lower = np.where(
            active & (residual < 0.0),
            middle,
            lower,
        )

        upper = np.where(
            active & (residual >= 0.0),
            middle,
            upper,
        )

    if np.any(
        active
        & ((upper - lower) > tolerance)
    ):
        raise RuntimeError(
            "Density bracket exceeds tolerance "
            "after max_iter iterations."
        )

    return np.where(
        active,
        lower + 0.5 * (upper - lower),
        rho_floor,
    )


# ============================================================
# COLLOCATED BARYCENTRIC PROXIMAL UPDATE
# ============================================================


def barycentric_proximal_update(
    r_input,
    z_input,
    times,
    theta2,
    theta3,
    tau_rho,
    tau_m,
    max_root_iter=60,
    root_tolerance=1e-12,
    *,
    rho_floor=0.0,
):
    """
    Compute the pointwise constrained barycentric proximal map.

    Minimize over r >= rho_floor:

        (r-r_input)^2 / (2*tau_rho)
        + |z-z_input|^2 / (2*tau_m)
        + f_theta(r,z),

    where

        f_theta(r,z)
        =
        sum_i |Q_i^{-1}z_i - mean(Q^{-1}z)|^2
        / (3*r).

    r_input has shape (Nt, ...).
    z_input has shape r_input.shape + (6,).
    times contains the interval midpoint times.

    The momentum update uses the constrained density returned
    by the scalar solve. No denominator clipping is used.

    With rho_floor=0, the closed perspective permits common
    moving-frame momentum at zero density.

    Uniform space-time L2 weights cancel between the action
    and proximal metric.
    """
    r_input = _array(
        r_input,
        "r_input",
    )

    if (
        r_input.ndim < 1
        or r_input.shape[0] < 1
    ):
        raise ValueError(
            "r_input must have a nonempty time axis."
        )

    z_input = _array(
        z_input,
        "z_input",
        r_input.shape + (6,),
    )

    times = _array(
        times,
        "times",
        (r_input.shape[0],),
    )

    if np.any(
        (times < 0.0) | (times > 1.0)
    ):
        raise ValueError(
            "times must lie in [0,1]."
        )

    if (
        not np.isfinite(theta2)
        or not np.isfinite(theta3)
    ):
        raise ValueError(
            "Angles must be finite."
        )

    _positive(tau_rho, "tau_rho")
    _positive(tau_m, "tau_m")

    rho_floor = _validate_rho_floor(rho_floor)

    r_new = np.empty_like(r_input)
    z_new = np.empty_like(z_input)

    for k, time in enumerate(times):
        blocks = [
            z_input[k, ..., 2*i:2*i+2]
            for i in range(3)
        ]

        b = rotate_three_blocks(
            *blocks,
            time=time,
            theta2=theta2,
            theta3=theta3,
            inverse=True,
        )

        mean = (
            b[0] + b[1] + b[2]
        ) / 3.0

        relative = [
            block - mean
            for block in b
        ]

        B = sum(
            np.sum(block**2, axis=-1)
            for block in relative
        )

        r = solve_density_scalar(
            rho_old=r_input[k],
            q_squared=B,
            a=np.zeros_like(B),
            tau_rho=tau_rho,
            tau_m=tau_m,
            max_iter=max_root_iter,
            tolerance=root_tolerance,
            rho_floor=rho_floor,
        )

        factor = (
            r / (r + 2.0 * tau_m / 3.0)
        )

        updated = [
            mean
            + factor[..., None] * block
            for block in relative
        ]

        laboratory = rotate_three_blocks(
            *updated,
            time=time,
            theta2=theta2,
            theta3=theta3,
            inverse=False,
        )

        r_new[k] = r

        for i, block in enumerate(laboratory):
            z_new[
                k, ..., 2*i:2*i+2
            ] = block

    return r_new, z_new


# ============================================================
# TERMINAL MARGINAL ADJOINT
# ============================================================


def terminal_marginal_dual_adjoint(
    psis_bar,
    cell_shape,
    h,
):
    """
    Sum terminal marginal adjoints in the existing spatial L2
    convention.

    Only terminal marginals are constrained.
    """
    _positive(h, "h")

    if (
        len(psis_bar) != 3
        or len(cell_shape) != 6
    ):
        raise ValueError(
            "Three marginal duals and six "
            "spatial axes are required."
        )

    result = np.zeros(
        cell_shape,
        dtype=float,
    )

    for i, psi in enumerate(psis_bar):
        psi = _array(
            psi,
            f"psi[{i}]",
            tuple(cell_shape[2*i:2*i+2]),
        )

        result += marginal_l2_adjoint(
            psi,
            marginal_index=i,
            product_shape=cell_shape,
            h=h,
        )

    return result


# ============================================================
# SPLIT PRIMAL UPDATE
# ============================================================


def primal_update(
    rho_old,
    momentum_old,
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
    max_root_iter=60,
    root_tolerance=1e-12,
    *,
    r_old,
    z_old,
    eta,
    eta_previous,
    xi,
    xi_previous,
    rho_floor=0.0,
):
    """
    Perform one split primal step for fixed theta.

    Lagrangian:

        sum f_theta(r,z)
        + <phi, K_theta(rho,m)>
        + sum_i <psi_i, T_i rho[-1] - mu_i>
        + <eta, r - M_t rho>
        + <xi, z - C_h m>.

    rho_old:
        Shape (Nt+1,) + six-dimensional cell_shape.

    momentum_old:
        Six interior-face arrays with leading time dimension Nt.

    phi, phi_previous, r_old, eta, eta_previous:
        Shape (Nt,) + cell_shape.

    z_old, xi, xi_previous:
        Shape (Nt,) + cell_shape + (6,).

    tau_rho is used for both rho and r.
    tau_m is used for both m and z.

    rho_floor constrains auxiliary r only. Nodal rho remains
    nonnegative, and rho[0] is preserved exactly.

    Returns
    -------
    rho_new, momentum_new, r_new, z_new, phi_bar, psis_bar.
    """
    _positive(dt, "dt")
    _positive(h, "h")
    _positive(tau_rho, "tau_rho")
    _positive(tau_m, "tau_m")

    phi = _array(phi, "phi")

    if (
        phi.ndim != 7
        or phi.shape[0] < 1
        or min(phi.shape[1:]) < 2
    ):
        raise ValueError(
            "phi must have shape (Nt,) plus six "
            "spatial axes of size at least two."
        )

    nt = phi.shape[0]
    cell_shape = phi.shape[1:]

    if not np.isclose(
        nt * dt,
        1.0,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            "The time grid must cover [0,1]: Nt*dt=1."
        )

    rho_old = _array(
        rho_old,
        "rho_old",
        (nt + 1,) + cell_shape,
    )

    if np.any(rho_old[0] < 0.0):
        raise ValueError(
            "The prescribed initial density "
            "must be nonnegative."
        )

    if len(momentum_old) != 6:
        raise ValueError(
            "Six face momentum components are required."
        )

    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            _array(
                momentum_old[axis],
                f"momentum[{axis}]",
                (nt,) + tuple(face_shape),
            )
        )

    r_old = _array(
        r_old,
        "r_old",
        phi.shape,
    )

    z_old = _array(
        z_old,
        "z_old",
        phi.shape + (6,),
    )

    eta = _array(
        eta,
        "eta",
        phi.shape,
    )

    eta_previous = _array(
        eta_previous,
        "eta_previous",
        phi.shape,
    )

    xi = _array(
        xi,
        "xi",
        phi.shape + (6,),
    )

    xi_previous = _array(
        xi_previous,
        "xi_previous",
        phi.shape + (6,),
    )

    # 1. Extrapolate the dual variables.
    phi_bar = extrapolate_phi(
        phi,
        phi_previous,
    )

    psis_bar = extrapolate_marginal_duals(
        psis,
        psis_previous,
    )

    eta_bar = 2.0 * eta - eta_previous
    xi_bar = 2.0 * xi - xi_previous

    # 2. Coupled collocated proximal update.
    times = (
        np.arange(nt) + 0.5
    ) * dt

    r_new, z_new = barycentric_proximal_update(
        r_input=(
            r_old - tau_rho * eta_bar
        ),
        z_input=(
            z_old - tau_m * xi_bar
        ),
        times=times,
        theta2=theta2,
        theta3=theta3,
        tau_rho=tau_rho,
        tau_m=tau_m,
        max_root_iter=max_root_iter,
        root_tolerance=root_tolerance,
        rho_floor=rho_floor,
    )

    # 3. Continuity and terminal marginal adjoints.
    rho_dual, momentum_dual = continuity_adjoint(
        phi_bar,
        dt,
        h,
        theta2,
        theta3,
    )

    rho_dual[-1] += terminal_marginal_dual_adjoint(
        psis_bar,
        cell_shape,
        h,
    )

    # 4. Nodal density update.
    rho_new = np.maximum(
        rho_old
        - tau_rho * (
            rho_dual
            - time_average_adjoint(eta_bar)
        ),
        rho_floor,
    )

    # Preserve the supplied discretization of delta_0.
    rho_new[0] = rho_old[0]

    # 5. Staggered momentum update.
    xi_faces = center_momentum_adjoint(
        xi_bar
    )

    momentum_new = [
        momentum[axis]
        - tau_m * (
            momentum_dual[axis]
            - xi_faces[axis]
        )
        for axis in range(6)
    ]

    return (
        rho_new,
        momentum_new,
        r_new,
        z_new,
        phi_bar,
        psis_bar,
    )