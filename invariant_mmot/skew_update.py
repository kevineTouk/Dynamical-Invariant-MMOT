"""Angle derivatives of the split discrete Lagrangian, theta1=0."""

import numpy as np

from invariant_mmot.geometry import (
    J2,
    rotate_three_blocks,
)
from invariant_mmot.averaging_operators import (
    time_average,
    interpolate_cell_to_faces,
)
from invariant_mmot.differential_operators import (
    gradient_cell_to_faces,
)
from invariant_mmot.continuity import (
    build_rotation_drift_faces,
)


# ============================================================
# VALIDATION
# ============================================================


def _positive(value, name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be finite and positive."
        )


def _array(value, name):
    value = np.asarray(value, dtype=float)

    if not np.all(np.isfinite(value)):
        raise ValueError(
            f"{name} must be finite."
        )

    return value


def _validate_skew_state(
    rho,
    phi,
    marginal_index,
    dt,
    h,
):
    _positive(dt, "dt")
    _positive(h, "h")

    rho = _array(rho, "rho")
    phi = _array(phi, "phi")

    if marginal_index not in (0, 1, 2):
        raise ValueError(
            "marginal_index must be 0, 1, or 2."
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

    nt = rho.shape[0] - 1
    cell_shape = rho.shape[1:]

    if phi.shape != (nt,) + cell_shape:
        raise ValueError(
            "phi has incompatible shape."
        )

    return rho, phi, nt, cell_shape


# ============================================================
# COORDINATES
# ============================================================


def build_1d_cell_coordinates(grid_size, h):
    _positive(h, "h")

    if (
        not isinstance(grid_size, (int, np.integer))
        or grid_size < 2
    ):
        raise ValueError(
            "grid_size must be an integer >= 2."
        )

    return (
        np.arange(grid_size)
        - 0.5 * (grid_size - 1)
    ) * h


def build_1d_face_coordinates(grid_size, h):
    coordinates = build_1d_cell_coordinates(
        grid_size,
        h,
    )

    return 0.5 * (
        coordinates[:-1] + coordinates[1:]
    )


def _broadcast_coordinate(
    values,
    axis,
    target_shape,
):
    values = np.asarray(values, dtype=float)

    if len(target_shape) != 6 or axis not in range(6):
        raise ValueError(
            "Expected six axes and axis in range(6)."
        )

    if values.shape != (target_shape[axis],):
        raise ValueError(
            "Coordinate length does not match target axis."
        )

    shape = [1] * 6
    shape[axis] = len(values)

    return np.broadcast_to(
        values.reshape(shape),
        target_shape,
    )


# ============================================================
# CONTINUITY CONTRIBUTION
# ============================================================


def compute_skew_moment(
    rho,
    phi,
    marginal_index,
    dt,
    h,
):
    """
    Face-consistent moment

        S_i = integral rho grad_i(phi) x_i^T.

    Each row uses its own face grid, matching continuity.py.
    """
    rho, phi, nt, cell_shape = _validate_skew_state(
        rho,
        phi,
        marginal_index,
        dt,
        h,
    )

    axes = (
        2 * marginal_index,
        2 * marginal_index + 1,
    )

    midpoint_density = time_average(rho)

    S = np.zeros((2, 2))
    coordinates = {}

    for row, axis in enumerate(axes):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        for col, coordinate_axis in enumerate(axes):
            if coordinate_axis == axis:
                values = build_1d_face_coordinates(
                    cell_shape[coordinate_axis],
                    h,
                )
            else:
                values = build_1d_cell_coordinates(
                    cell_shape[coordinate_axis],
                    h,
                )

            coordinates[row, col] = _broadcast_coordinate(
                values,
                coordinate_axis,
                tuple(face_shape),
            )

    for k in range(nt):
        density_faces = interpolate_cell_to_faces(
            midpoint_density[k]
        )

        gradient_faces = gradient_cell_to_faces(
            phi[k],
            h,
        )

        for row, axis in enumerate(axes):
            for col in range(2):
                S[row, col] += (
                    dt
                    * h**6
                    * np.sum(
                        density_faces[axis]
                        * gradient_faces[axis]
                        * coordinates[row, col]
                    )
                )

    return S


def skew_signal_from_moment(S):
    """
    Continuity-only signal: 0.5*<S,J>_F.

    This is not the full invariant-action update signal.
    """
    S = _array(S, "S")

    if S.shape != (2, 2):
        raise ValueError(
            "S must have shape (2,2)."
        )

    return float(
        0.5 * np.sum(S * J2)
    )


def build_skew_drift_derivative_faces(
    cell_shape,
    h,
    marginal_index,
):
    """Derivative of the face drift for either free angle."""
    if marginal_index not in (1, 2):
        raise ValueError(
            "marginal_index must be 1 or 2; theta1 is fixed."
        )

    return build_rotation_drift_faces(
        cell_shape,
        h,
        float(marginal_index == 1),
        float(marginal_index == 2),
    )


def compute_discrete_theta_derivative(
    rho,
    phi,
    marginal_index,
    dt,
    h,
):
    """
    Continuity contribution only:

        d<phi,K_theta>/dtheta_i = -<S_i,J>_F.

    Includes the dt*h**6 quadrature weight.
    """
    if marginal_index not in (1, 2):
        raise ValueError(
            "marginal_index must be 1 or 2; theta1 is fixed."
        )

    S = compute_skew_moment(
        rho,
        phi,
        marginal_index,
        dt,
        h,
    )

    return float(
        -np.sum(S * J2)
    )


def compute_discrete_skew_signal(
    rho,
    phi,
    marginal_index,
    dt,
    h,
):
    """Continuity-only signal: -0.5 times its angle derivative."""
    return (
        -0.5
        * compute_discrete_theta_derivative(
            rho,
            phi,
            marginal_index,
            dt,
            h,
        )
    )


# ============================================================
# EXPLICIT ACTION CONTRIBUTION
# ============================================================

def compute_action_theta_derivatives(
    r,
    z,
    theta2,
    theta3,
    dt,
    h,
):
    """
    Partial derivatives of J_theta(r,z), holding r,z fixed.

    Let b_i = Q_i^{-1}z_i and b_bar = mean_i b_i. Then

        d f_theta / d theta_i
        =
        -2*t/(3*r) * (b_i-b_bar) dot J b_i.

    Uses interval midpoint times and weight dt*h**6.

    At r=0,z=0, the derivative is zero.
    At r=0 with nonzero z, stop and report momentum magnitudes
    to distinguish floating-point remnants from substantial
    vacuum momentum. No density clipping is applied.
    """
    _positive(dt, "dt")
    _positive(h, "h")

    r = _array(r, "r")
    z = _array(z, "z")

    if (
        r.ndim != 7
        or r.shape[0] < 1
        or min(r.shape[1:]) < 2
        or z.shape != r.shape + (6,)
    ):
        raise ValueError(
            "Expected r shape (Nt,) plus six spatial axes "
            "and z shape r.shape+(6,)."
        )

    if (
        np.any(r < 0.0)
        or not np.isfinite(theta2)
        or not np.isfinite(theta3)
    ):
        raise ValueError(
            "Density must be nonnegative and angles finite."
        )

    if not np.isclose(
        r.shape[0] * dt,
        1.0,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            "Nt*dt must equal 1."
        )

    # --------------------------------------------------------
    # Diagnose momentum at exactly zero density.
    # --------------------------------------------------------

    zero_density = r == 0.0
    vacuum_vectors = z[zero_density]

    if np.any(vacuum_vectors != 0.0):
        vacuum_norms = np.linalg.norm(
            vacuum_vectors,
            axis=-1,
        )

        overall_norms = np.linalg.norm(
            z,
            axis=-1,
        )

        nonzero_vacuum_cells = np.count_nonzero(
            np.any(
                vacuum_vectors != 0.0,
                axis=-1,
            )
        )

        raise ValueError(
            "Angle update encountered momentum at zero density.\n"
            f"Number of zero-density cells: "
            f"{np.count_nonzero(zero_density)}\n"
            f"Number with nonzero momentum: "
            f"{nonzero_vacuum_cells}\n"
            f"Maximum vacuum momentum norm: "
            f"{np.max(vacuum_norms):.16e}\n"
            f"Maximum overall momentum norm: "
            f"{np.max(overall_norms):.16e}"
        )

    # --------------------------------------------------------
    # Action derivatives at positive density.
    # Zero-density cells with z=0 contribute zero.
    # --------------------------------------------------------

    derivatives = np.zeros(2)

    for k in range(r.shape[0]):
        time = (k + 0.5) * dt

        blocks = rotate_three_blocks(
            *[
                z[k, ..., 2*i:2*i+2]
                for i in range(3)
            ],
            time=time,
            theta2=theta2,
            theta3=theta3,
            inverse=True,
        )

        mean = sum(blocks) / 3.0

        for j, i in enumerate((1, 2)):
            block = blocks[i]

            J_block = np.stack(
                (
                    -block[..., 1],
                    block[..., 0],
                ),
                axis=-1,
            )

            dot = np.sum(
                (block - mean) * J_block,
                axis=-1,
            )

            ratio = np.zeros_like(r[k])

            np.divide(
                dot,
                r[k],
                out=ratio,
                where=r[k] > 0.0,
            )

            derivatives[j] += (
                dt
                * h**6
                * (-2.0 * time / 3.0)
                * np.sum(ratio)
            )

    return (
        float(derivatives[0]),
        float(derivatives[1]),
    )


# ============================================================
# COMPLETE ANGLE UPDATE
# ============================================================


def update_one_theta(theta, signal, tau_E):
    """Return theta+tau_E*signal and its increment."""
    _positive(tau_E, "tau_E")

    if (
        not np.isfinite(theta)
        or not np.isfinite(signal)
    ):
        raise ValueError(
            "theta and signal must be finite."
        )

    increment = float(
        tau_E * signal
    )

    return (
        float(theta + increment),
        increment,
    )


def update_skew_parameters(
    rho,
    phi,
    theta2,
    theta3,
    dt,
    h,
    tau_E,
    *,
    r,
    z,
):
    """
    Angle step for the split discrete Lagrangian.

    Pass r,z and current non-extrapolated phi from solve_inner.

    At infeasible iterates, r,z are independent split variables;
    they are not automatically replaced by M_t rho,C_h m.

    Auxiliary constraint pairings and terminal constraints have
    no explicit theta dependence.

    Preserve the generator Frobenius metric:

        signal_i
        = -0.5 * (
            action_derivative_i
            + continuity_derivative_i
        ).

    Since ||J||_F^2=2, the scalar angle metric is 2*dtheta_i^2.

    This is a partial Lagrangian gradient. It does not guarantee
    descent of the optimized value when the inner solve has not
    reached a saddle point.
    """
    _positive(tau_E, "tau_E")

    rho, phi, nt, cell_shape = _validate_skew_state(
        rho,
        phi,
        1,
        dt,
        h,
    )

    if (
        np.shape(r) != (nt,) + cell_shape
        or np.shape(z) != (nt,) + cell_shape + (6,)
    ):
        raise ValueError(
            "Auxiliary variables must match the rho/phi grid."
        )

    S2 = compute_skew_moment(
        rho,
        phi,
        1,
        dt,
        h,
    )

    S3 = compute_skew_moment(
        rho,
        phi,
        2,
        dt,
        h,
    )

    continuity2 = float(
        -np.sum(S2 * J2)
    )

    continuity3 = float(
        -np.sum(S3 * J2)
    )

    action2, action3 = compute_action_theta_derivatives(
        r,
        z,
        theta2,
        theta3,
        dt,
        h,
    )

    derivative2 = continuity2 + action2
    derivative3 = continuity3 + action3

    signal2 = -0.5 * derivative2
    signal3 = -0.5 * derivative3

    theta2_new, delta2 = update_one_theta(
        theta2,
        signal2,
        tau_E,
    )

    theta3_new, delta3 = update_one_theta(
        theta3,
        signal3,
        tau_E,
    )

    diagnostics = {
        "S2": S2,
        "S3": S3,
        "action_derivative2": action2,
        "action_derivative3": action3,
        "continuity_derivative2": continuity2,
        "continuity_derivative3": continuity3,
        "derivative2": derivative2,
        "derivative3": derivative3,
        "signal2": signal2,
        "signal3": signal3,
        "delta_theta2": delta2,
        "delta_theta3": delta3,
        "theta_increment_norm": float(
            np.hypot(delta2, delta3)
        ),
    }

    return theta2_new, theta3_new, diagnostics

# ============================================================
# ANGLE REPRESENTATION
# ============================================================


def theta_to_degrees(theta):
    return float(np.rad2deg(theta))


def skew_angles_degrees(theta2, theta3):
    return (
        theta_to_degrees(theta2),
        theta_to_degrees(theta3),
    )