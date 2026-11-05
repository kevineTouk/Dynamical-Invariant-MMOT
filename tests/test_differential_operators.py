import numpy as np

from invariant_mmot.differential_operators import (
    gradient_cell_to_faces,
    divergence_faces_to_cells,
    time_difference,
    time_difference_adjoint,
)


def test_gradient_shapes():
    phi = np.zeros((4, 5, 6))
    h = 0.2

    grad = gradient_cell_to_faces(phi, h)

    assert len(grad) == 3

    assert grad[0].shape == (3, 5, 6)
    assert grad[1].shape == (4, 4, 6)
    assert grad[2].shape == (4, 5, 5)


def test_spatial_adjoint_identity():
    """
    Verify

        <G_h phi, m>
        =
        - <phi, D_h m>.

    This is the discrete integration-by-parts identity
    that we will need later in the primal-dual derivation.
    """

    rng = np.random.default_rng(1234)

    cell_shape = (4, 3, 5)
    h = 0.25

    phi = rng.standard_normal(cell_shape)

    grad_phi = gradient_cell_to_faces(phi, h)

    flux = [
        rng.standard_normal(g.shape)
        for g in grad_phi
    ]

    div_flux = divergence_faces_to_cells(
        flux,
        cell_shape,
        h,
    )

    lhs = sum(
        np.sum(g * f)
        for g, f in zip(grad_phi, flux)
    )

    rhs = -np.sum(phi * div_flux)

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-12,
        atol=1e-12,
    )


def test_divergence_of_zero_flux_is_zero():
    cell_shape = (4, 3, 5)
    h = 0.25

    flux = []

    for axis in range(len(cell_shape)):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        flux.append(
            np.zeros(tuple(face_shape))
        )

    div_flux = divergence_faces_to_cells(
        flux,
        cell_shape,
        h,
    )

    assert np.allclose(div_flux, 0.0)


def test_time_difference_values():
    dt = 0.5

    rho = np.array(
        [
            [1.0, 2.0],
            [2.0, 4.0],
            [4.0, 8.0],
        ]
    )

    result = time_difference(rho, dt)

    expected = np.array(
        [
            [2.0, 4.0],
            [4.0, 8.0],
        ]
    )

    assert np.allclose(result, expected)


def test_time_difference_adjoint_identity():
    """
    Verify

        <D_t rho, phi>
        =
        <rho, D_t^* phi>.
    """

    rng = np.random.default_rng(5678)

    Nt = 4
    spatial_shape = (3, 2)
    dt = 0.1

    rho = rng.standard_normal(
        (Nt + 1,) + spatial_shape
    )

    phi = rng.standard_normal(
        (Nt,) + spatial_shape
    )

    Dt_rho = time_difference(
        rho,
        dt,
    )

    Dt_star_phi = time_difference_adjoint(
        phi,
        dt,
    )

    lhs = np.sum(Dt_rho * phi)
    rhs = np.sum(rho * Dt_star_phi)

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-12,
        atol=1e-12,
    )


def test_time_difference_adjoint_endpoints():
    """
    Check explicitly the endpoint contributions in D_t^*.
    """

    dt = 0.5

    phi = np.array(
        [
            [1.0],
            [3.0],
            [7.0],
        ]
    )

    result = time_difference_adjoint(
        phi,
        dt,
    )

    expected = np.array(
        [
            [-2.0],
            [-4.0],
            [-8.0],
            [14.0],
        ]
    )

    assert np.allclose(
        result,
        expected,
    )