import numpy as np

from invariant_mmot.differential_operators import (
    gradient_cell_to_faces,
    time_difference_adjoint,
)

from invariant_mmot.averaging_operators import (
    time_average_adjoint,
    interpolate_faces_to_cells_adjoint,
)

from invariant_mmot.continuity import (
    build_rotation_drift_faces,
)


def continuity_adjoint(
    phi,
    dt,
    h,
    theta2,
    theta3,
):
    """
    Compute the Euclidean adjoint of the discrete
    invariant continuity operator.

    For

        K_E(rho, m)
        =
        D_t rho
        + D_h m
        + D_h(B_E I_h M_t rho),

    the adjoint is

        K_E^* phi
        =
        (
            D_t^* phi
            - M_t^* I_h^*(B_E G_h phi),
            -G_h phi
        ).

    Parameters
    ----------
    phi : ndarray
        Dual variable of shape

            (Nt,) + cell_shape.

    dt : float
        Time step.

    h : float
        Spatial mesh size.

    theta2, theta3 : float
        Fixed skew parameters.

    Returns
    -------
    rho_adjoint : ndarray
        Density component of K_E^* phi,
        with shape

            (Nt + 1,) + cell_shape.

    momentum_adjoint : list of ndarray
        Six face-centered momentum components.
    """

    phi = np.asarray(phi, dtype=float)

    Nt = phi.shape[0]
    cell_shape = phi.shape[1:]

    if len(cell_shape) != 6:
        raise ValueError(
            "phi must live on a 6D product-space grid."
        )

    drift_faces = build_rotation_drift_faces(
        cell_shape,
        h,
        theta2,
        theta3,
    )

    # Contribution from D_t rho.
    rho_adjoint = time_difference_adjoint(
        phi,
        dt,
    )

    # Stores the spatial drift contribution
    # before applying M_t^*.
    drift_density = np.zeros_like(phi)

    momentum_adjoint = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum_adjoint.append(
            np.zeros(
                (Nt,) + tuple(face_shape),
                dtype=float,
            )
        )

    for k in range(Nt):

        grad_phi = gradient_cell_to_faces(
            phi[k],
            h,
        )

        weighted_faces = []

        for axis in range(6):

            # D_h^* phi = -G_h phi
            momentum_adjoint[axis][k] = (
                -grad_phi[axis]
            )

            # Contribution from
            #
            # D_h(B_E I_h M_t rho).
            #
            # Since D_h^* = -G_h,
            # this gives
            #
            # - I_h^*(B_E G_h phi).

            weighted_faces.append(
                -drift_faces[axis]
                * grad_phi[axis]
            )

        drift_density[k] = (
            interpolate_faces_to_cells_adjoint(
                weighted_faces,
                cell_shape,
            )
        )

    rho_adjoint += time_average_adjoint(
        drift_density
    )

    return rho_adjoint, momentum_adjoint