import numpy as np

from invariant_mmot.continuity import (
    build_rotation_drift_faces,
    continuity_residual,
)


def test_rotation_drift_first_marginal_is_zero():
    cell_shape = (3, 3, 3, 3, 3, 3)
    h = 0.5

    drift = build_rotation_drift_faces(
        cell_shape,
        h,
        theta2=0.4,
        theta3=-0.3,
    )

    assert np.allclose(
        drift[0],
        0.0,
    )

    assert np.allclose(
        drift[1],
        0.0,
    )


def test_zero_state_has_zero_residual():
    Nt = 2
    cell_shape = (2, 2, 2, 2, 2, 2)

    dt = 0.5
    h = 1.0

    rho = np.zeros(
        (Nt + 1,) + cell_shape
    )

    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (Nt,) + tuple(face_shape)
            )
        )

    residual = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2=0.4,
        theta3=-0.3,
    )

    assert np.allclose(
        residual,
        0.0,
    )


def test_constant_density_zero_theta_zero_momentum():
    """
    If rho is constant in time and space,
    m = 0, and theta = 0,
    then the continuity residual must vanish.
    """

    Nt = 3
    cell_shape = (2, 2, 2, 2, 2, 2)

    dt = 0.25
    h = 1.0

    rho = np.ones(
        (Nt + 1,) + cell_shape
    )

    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (Nt,) + tuple(face_shape)
            )
        )

    residual = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2=0.0,
        theta3=0.0,
    )

    assert np.allclose(
        residual,
        0.0,
    )


def test_stationary_radial_density_under_rotation():
    """
    A density depending only on |x2|^2 and |x3|^2
    should be invariant under the rotational drift,
    up to discretization error.

    This is a structural test of the skew drift.
    """

    Nt = 1
    cell_shape = (3, 3, 3, 3, 3, 3)

    dt = 1.0
    h = 0.5

    coords = [
        (
            np.arange(N)
            + 0.5
            - N / 2.0
        ) * h
        for N in cell_shape
    ]

    grids = np.meshgrid(
        *coords,
        indexing="ij",
    )

    x21 = grids[2]
    x22 = grids[3]

    x31 = grids[4]
    x32 = grids[5]

    spatial_rho = np.exp(
        -(
            x21**2
            + x22**2
            + x31**2
            + x32**2
        )
    )

    rho = np.stack(
        [
            spatial_rho,
            spatial_rho,
        ],
        axis=0,
    )

    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (Nt,) + tuple(face_shape)
            )
        )

    residual = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2=0.4,
        theta3=-0.3,
    )

    assert np.max(
        np.abs(residual)
    ) < 1.0