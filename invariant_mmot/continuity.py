import numpy as np

from invariant_mmot.differential_operators import (
    divergence_faces_to_cells,
    time_difference,
)
from invariant_mmot.averaging_operators import (
    time_average,
    interpolate_cell_to_faces,
)


def build_cell_coordinates(cell_shape, h):
    """
    Build centered one-dimensional coordinate arrays
    for each spatial axis.

    Parameters
    ----------
    cell_shape : tuple
        Shape of the cell-centered spatial grid.

    h : float
        Spatial mesh size.

    Returns
    -------
    coordinates : list of ndarray
        coordinates[r] contains the cell-center coordinates
        along spatial direction r.
    """

    if h <= 0:
        raise ValueError("h must be positive.")

    coordinates = []

    for N in cell_shape:
        x = (
            np.arange(N)
            + 0.5
            - N / 2.0
        ) * h

        coordinates.append(x)

    return coordinates


def build_rotation_drift_faces(
    cell_shape,
    h,
    theta2,
    theta3,
):
    """
    Construct the six components of the drift field

        b_E(x) = E x

    on the interior faces of the six-dimensional product grid.

    Coordinates are ordered as

        (
            x1_1, x1_2,
            x2_1, x2_2,
            x3_1, x3_2
        ).

    With the gauge theta1 = 0,

        b_E(x)
        =
        (
            0,
            0,
            -theta2 * x2_2,
             theta2 * x2_1,
            -theta3 * x3_2,
             theta3 * x3_1
        ).

    Parameters
    ----------
    cell_shape : tuple
        Six-dimensional spatial grid shape.

    h : float
        Spatial mesh size.

    theta2, theta3 : float
        Skew parameters for marginals 2 and 3.

    Returns
    -------
    drift_faces : list of ndarray
        Six face-centered drift components.
    """

    if len(cell_shape) != 6:
        raise ValueError(
            "cell_shape must have length 6."
        )

    coordinates = build_cell_coordinates(
        cell_shape,
        h,
    )

    drift_faces = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1
        face_shape = tuple(face_shape)

        if axis in (0, 1):
            values = np.zeros(
                face_shape,
                dtype=float,
            )

        elif axis == 2:
            shape = [1] * 6
            shape[3] = cell_shape[3]

            values = np.broadcast_to(
                -theta2
                * coordinates[3].reshape(shape),
                face_shape,
            ).copy()

        elif axis == 3:
            shape = [1] * 6
            shape[2] = cell_shape[2]

            values = np.broadcast_to(
                theta2
                * coordinates[2].reshape(shape),
                face_shape,
            ).copy()

        elif axis == 4:
            shape = [1] * 6
            shape[5] = cell_shape[5]

            values = np.broadcast_to(
                -theta3
                * coordinates[5].reshape(shape),
                face_shape,
            ).copy()

        else:  # axis == 5
            shape = [1] * 6
            shape[4] = cell_shape[4]

            values = np.broadcast_to(
                theta3
                * coordinates[4].reshape(shape),
                face_shape,
            ).copy()

        drift_faces.append(values)

    return drift_faces


def continuity_residual(
    rho,
    momentum,
    dt,
    h,
    theta2,
    theta3,
):
    """
    Compute the discrete invariant continuity residual

        K_E(rho, m)
        =
        D_t rho
        +
        D_h(
            m
            +
            B_E I_h M_t rho
        ).

    Parameters
    ----------
    rho : ndarray
        Density with shape

            (Nt + 1,) + cell_shape.

    momentum : list of ndarray
        momentum[r] has shape

            (Nt,) + face_shape_r.

    dt : float
        Time step.

    h : float
        Spatial mesh size.

    theta2, theta3 : float
        Fixed skew parameters.

    Returns
    -------
    residual : ndarray
        Continuity residual with shape

            (Nt,) + cell_shape.
    """

    rho = np.asarray(
        rho,
        dtype=float,
    )

    Nt = rho.shape[0] - 1
    cell_shape = rho.shape[1:]

    if len(cell_shape) != 6:
        raise ValueError(
            "rho must live on a 6D product-space grid."
        )

    if len(momentum) != 6:
        raise ValueError(
            "momentum must contain six components."
        )

    drift_faces = build_rotation_drift_faces(
        cell_shape,
        h,
        theta2,
        theta3,
    )

    residual = time_difference(
        rho,
        dt,
    )

    rho_mid = time_average(rho)

    for k in range(Nt):
        rho_faces = interpolate_cell_to_faces(
            rho_mid[k]
        )

        total_flux = []

        for axis in range(6):
            rotational_flux = (
                drift_faces[axis]
                * rho_faces[axis]
            )

            total_flux.append(
                momentum[axis][k]
                + rotational_flux
            )

        residual[k] += (
            divergence_faces_to_cells(
                total_flux,
                cell_shape,
                h,
            )
        )

    return residual