import numpy as np

from invariant_mmot.averaging_operators import (
    time_average,
    interpolate_cell_to_faces,
)

from invariant_mmot.dual import (
    dual_time_gradient,
)

from invariant_mmot.differential_operators import (
    gradient_cell_to_faces,
)


def product_increment_norm(
    rho_old,
    momentum_old,
    phi_old,
    psis_old,
    rho_new,
    momentum_new,
    phi_new,
    psis_new,
    dt,
    h,
):
    """
    Compute the norm of one full inner-iteration increment

        (
            rho_new - rho_old,
            m_new - m_old,
            phi_new - phi_old,
            psi_new - psi_old
        )

    in the product space

        L2(Q)
        x L2(Q; R^6)
        x H1(Q)
        x (L2(R^2))^3.

    Discrete quadrature weights are included.

    Parameters
    ----------
    rho_old, rho_new : ndarray
        Density arrays with shape

            (Nt + 1,) + cell_shape.

    momentum_old, momentum_new : list of ndarray
        Six face-centered momentum components.

    phi_old, phi_new : ndarray
        Continuity dual variables with shape

            (Nt,) + cell_shape.

    psis_old, psis_new : sequence of length 3
        Terminal marginal dual variables.

    dt : float
        Time step.

    h : float
        Spatial mesh size.

    Returns
    -------
    norm : float
        Product-space norm of the increment.
    """

    if dt <= 0:
        raise ValueError(
            "dt must be positive."
        )

    if h <= 0:
        raise ValueError(
            "h must be positive."
        )

    rho_old = np.asarray(
        rho_old,
        dtype=float,
    )

    rho_new = np.asarray(
        rho_new,
        dtype=float,
    )

    phi_old = np.asarray(
        phi_old,
        dtype=float,
    )

    phi_new = np.asarray(
        phi_new,
        dtype=float,
    )

    if rho_old.shape != rho_new.shape:
        raise ValueError(
            "rho_old and rho_new must have "
            "the same shape."
        )

    if phi_old.shape != phi_new.shape:
        raise ValueError(
            "phi_old and phi_new must have "
            "the same shape."
        )

    if len(momentum_old) != 6:
        raise ValueError(
            "momentum_old must contain "
            "six components."
        )

    if len(momentum_new) != 6:
        raise ValueError(
            "momentum_new must contain "
            "six components."
        )

    if len(psis_old) != 3:
        raise ValueError(
            "psis_old must contain "
            "three components."
        )

    if len(psis_new) != 3:
        raise ValueError(
            "psis_new must contain "
            "three components."
        )

    spatial_weight = (
        dt * h**6
    )

    marginal_weight = (
        h**2
    )

    # ========================================================
    # Density increment
    # ========================================================

    delta_rho = (
        rho_new
        - rho_old
    )

    rho_part = (
        spatial_weight
        * np.sum(
            delta_rho**2
        )
    )

    # ========================================================
    # Momentum increment
    # ========================================================

    momentum_part = 0.0

    for axis in range(6):

        delta_m = (
            np.asarray(
                momentum_new[axis],
                dtype=float,
            )
            -
            np.asarray(
                momentum_old[axis],
                dtype=float,
            )
        )

        momentum_part += (
            spatial_weight
            * np.sum(
                delta_m**2
            )
        )

    # ========================================================
    # phi increment in H1
    #
    # ||delta_phi||_H1^2
    #
    #   =
    #
    # ||delta_phi||_L2^2
    # + ||G_t delta_phi||_L2^2
    # + sum_r ||G_r delta_phi||_L2^2.
    # ========================================================

    delta_phi = (
        phi_new
        - phi_old
    )

    phi_part = (
        spatial_weight
        * np.sum(
            delta_phi**2
        )
    )

    # Temporal derivative contribution.
    grad_t = dual_time_gradient(
        delta_phi,
        dt,
    )

    phi_part += (
        spatial_weight
        * np.sum(
            grad_t**2
        )
    )

    # Spatial derivative contribution.
    Nt = delta_phi.shape[0]

    for k in range(Nt):

        grad_x = (
            gradient_cell_to_faces(
                delta_phi[k],
                h,
            )
        )

        for axis in range(6):

            phi_part += (
                spatial_weight
                * np.sum(
                    grad_x[axis]**2
                )
            )

    # ========================================================
    # Terminal marginal dual increments
    # ========================================================

    psi_part = 0.0

    for i in range(3):

        delta_psi = (
            np.asarray(
                psis_new[i],
                dtype=float,
            )
            -
            np.asarray(
                psis_old[i],
                dtype=float,
            )
        )

        psi_part += (
            marginal_weight
            * np.sum(
                delta_psi**2
            )
        )

    total_squared = (
        rho_part
        + momentum_part
        + phi_part
        + psi_part
    )

    return float(
        np.sqrt(
            total_squared
        )
    )


def kinetic_action(
    rho,
    momentum,
    dt,
    h,
    density_floor=1e-14,
):
    """
    Compute the discrete kinetic action

        A_h(rho, m)
            =
        1/2
        * dt
        * h^6
        * sum
          |m|^2 / rho_face.

    The density used in the kinetic term is placed at
    the same space-time location as the momentum:

        rho_mid
            =
        M_t rho,

    followed by

        rho_face
            =
        I_h rho_mid.

    Parameters
    ----------
    rho : ndarray
        Density with shape

            (Nt + 1,) + cell_shape.

    momentum : list of ndarray
        Six face-centered momentum components.

    dt : float
        Time step.

    h : float
        Spatial mesh size.

    density_floor : float
        Numerical safeguard against division by zero.

    Returns
    -------
    action : float
        Discrete kinetic action.
    """

    if dt <= 0:
        raise ValueError(
            "dt must be positive."
        )

    if h <= 0:
        raise ValueError(
            "h must be positive."
        )

    if density_floor <= 0:
        raise ValueError(
            "density_floor must be positive."
        )

    rho = np.asarray(
        rho,
        dtype=float,
    )

    if len(momentum) != 6:
        raise ValueError(
            "momentum must contain six components."
        )

    Nt = rho.shape[0] - 1

    cell_shape = (
        rho.shape[1:]
    )

    if len(cell_shape) != 6:
        raise ValueError(
            "rho must live on a 6D spatial grid."
        )

    # ========================================================
    # Move rho to the same space-time locations as momentum
    # ========================================================

    rho_mid = time_average(
        rho
    )

    action_sum = 0.0

    for k in range(Nt):

        rho_faces = (
            interpolate_cell_to_faces(
                rho_mid[k]
            )
        )

        for axis in range(6):

            m = np.asarray(
                momentum[axis][k],
                dtype=float,
            )

            rho_face = np.asarray(
                rho_faces[axis],
                dtype=float,
            )

            if m.shape != rho_face.shape:
                raise ValueError(
                    f"Momentum component {axis} "
                    f"at time {k} has shape "
                    f"{m.shape}, but rho_face has "
                    f"shape {rho_face.shape}."
                )

            denominator = np.maximum(
                rho_face,
                density_floor,
            )

            action_sum += np.sum(
                m**2
                / denominator
            )

    return float(
        0.5
        * dt
        * h**6
        * action_sum
    )


def main_variables_increment_norm(
    rho_old,
    momentum_old,
    phi_old,
    rho_new,
    momentum_new,
    phi_new,
    dt,
    h,
):
    """
    Compute the increment norm of the main variables

        (rho, momentum, phi)

    in

        L2(Q) x L2(Q; R^6) x H1(Q).

    The quadrature and discrete gradients match
    product_increment_norm.

    Parameters
    ----------
    rho_old, rho_new : ndarray
        Density fields of shape (Nt + 1,) + cell_shape.

    momentum_old, momentum_new : sequence of six ndarrays
        Face-centered momentum components. Component a has
        shape (Nt,) + cell_shape with spatial axis a reduced
        by one.

    phi_old, phi_new : ndarray
        Interval-centered dual fields of shape
        (Nt,) + cell_shape.

    dt, h : float
        Positive time and space steps.

    Returns
    -------
    float
        The quadrature-weighted product norm of the increment.
    """

    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive.")

    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("h must be finite and positive.")

    rho_old = np.asarray(rho_old, dtype=float)
    rho_new = np.asarray(rho_new, dtype=float)

    phi_old = np.asarray(phi_old, dtype=float)
    phi_new = np.asarray(phi_new, dtype=float)

    if rho_old.ndim != 7 or rho_old.shape[0] < 2:
        raise ValueError(
            "rho_old must have shape (Nt + 1,) "
            "plus six spatial dimensions."
        )

    if rho_new.shape != rho_old.shape:
        raise ValueError(
            "rho_old and rho_new must have the same shape."
        )

    Nt = rho_old.shape[0] - 1
    cell_shape = rho_old.shape[1:]

    if min(cell_shape) < 2:
        raise ValueError(
            "Each spatial dimension must contain at least two cells."
        )

    expected_phi_shape = (Nt,) + cell_shape

    if (
        phi_old.shape != expected_phi_shape
        or phi_new.shape != expected_phi_shape
    ):
        raise ValueError(
            "phi_old and phi_new must have shape "
            "(Nt,) plus the six spatial dimensions of rho."
        )

    if (
        len(momentum_old) != 6
        or len(momentum_new) != 6
    ):
        raise ValueError(
            "Each momentum field must contain six components."
        )

    if not all(
        np.all(np.isfinite(value))
        for value in (rho_old, rho_new, phi_old, phi_new)
    ):
        raise ValueError(
            "Density and dual fields must be finite."
        )

    delta_rho = rho_new - rho_old
    delta_phi = phi_new - phi_old

    squared_sum = float(
        np.sum(delta_rho**2)
    )

    for axis in range(6):
        old_component = np.asarray(
            momentum_old[axis],
            dtype=float,
        )

        new_component = np.asarray(
            momentum_new[axis],
            dtype=float,
        )

        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        expected_shape = (Nt,) + tuple(face_shape)

        if (
            old_component.shape != expected_shape
            or new_component.shape != expected_shape
        ):
            raise ValueError(
                f"Momentum component {axis} must have "
                f"shape {expected_shape}."
            )

        if (
            not np.all(np.isfinite(old_component))
            or not np.all(np.isfinite(new_component))
        ):
            raise ValueError(
                f"Momentum component {axis} must be finite."
            )

        delta_m = new_component - old_component

        squared_sum += float(
            np.sum(delta_m**2)
        )

    # H1 contribution of the continuity multiplier.
    squared_sum += float(
        np.sum(delta_phi**2)
    )

    grad_t = dual_time_gradient(
        delta_phi,
        dt,
    )

    squared_sum += float(
        np.sum(grad_t**2)
    )

    for k in range(Nt):
        grad_x = gradient_cell_to_faces(
            delta_phi[k],
            h,
        )

        squared_sum += sum(
            float(np.sum(component**2))
            for component in grad_x
        )

    return float(
        np.sqrt(dt * h**6 * squared_sum)
    )