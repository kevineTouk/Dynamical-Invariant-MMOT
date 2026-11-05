import numpy as np

from invariant_mmot.continuity import (
    continuity_residual,
)

from invariant_mmot.continuity_adjoint import (
    continuity_adjoint,
)


def make_random_momentum(
    rng,
    Nt,
    cell_shape,
):
    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            rng.standard_normal(
                (Nt,) + tuple(face_shape)
            )
        )

    return momentum


def test_continuity_adjoint_shapes():
    Nt = 2
    cell_shape = (2, 2, 2, 2, 2, 2)

    dt = 0.5
    h = 1.0

    phi = np.zeros(
        (Nt,) + cell_shape
    )

    rho_adj, momentum_adj = continuity_adjoint(
        phi,
        dt,
        h,
        theta2=0.4,
        theta3=-0.3,
    )

    assert rho_adj.shape == (
        Nt + 1,
    ) + cell_shape

    assert len(momentum_adj) == 6

    for axis in range(6):

        expected_shape = list(cell_shape)
        expected_shape[axis] -= 1

        assert momentum_adj[axis].shape == (
            Nt,
        ) + tuple(expected_shape)


def test_continuity_adjoint_identity_zero_rotation():
    """
    Verify

        <K_E(rho,m), phi>
        =
        <rho, K_E^rho* phi>
        +
        <m, K_E^m* phi>

    first for E = 0.
    """

    rng = np.random.default_rng(12345)

    Nt = 3
    cell_shape = (2, 2, 2, 2, 2, 2)

    dt = 0.25
    h = 0.5

    rho = rng.standard_normal(
        (Nt + 1,) + cell_shape
    )

    momentum = make_random_momentum(
        rng,
        Nt,
        cell_shape,
    )

    phi = rng.standard_normal(
        (Nt,) + cell_shape
    )

    K = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2=0.0,
        theta3=0.0,
    )

    rho_adj, momentum_adj = continuity_adjoint(
        phi,
        dt,
        h,
        theta2=0.0,
        theta3=0.0,
    )

    lhs = np.sum(K * phi)

    rhs = np.sum(
        rho * rho_adj
    )

    rhs += sum(
        np.sum(
            momentum[axis]
            * momentum_adj[axis]
        )
        for axis in range(6)
    )

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-11,
        atol=1e-11,
    )


def test_continuity_adjoint_identity_with_rotation():
    """
    Same adjoint test with a genuinely nonzero
    invariant drift.
    """

    rng = np.random.default_rng(67890)

    Nt = 3
    cell_shape = (2, 2, 2, 2, 2, 2)

    dt = 0.2
    h = 0.4

    theta2 = 0.35
    theta3 = -0.55

    rho = rng.standard_normal(
        (Nt + 1,) + cell_shape
    )

    momentum = make_random_momentum(
        rng,
        Nt,
        cell_shape,
    )

    phi = rng.standard_normal(
        (Nt,) + cell_shape
    )

    K = continuity_residual(
        rho,
        momentum,
        dt,
        h,
        theta2,
        theta3,
    )

    rho_adj, momentum_adj = continuity_adjoint(
        phi,
        dt,
        h,
        theta2,
        theta3,
    )

    lhs = np.sum(K * phi)

    rhs = np.sum(
        rho * rho_adj
    )

    rhs += sum(
        np.sum(
            momentum[axis]
            * momentum_adj[axis]
        )
        for axis in range(6)
    )

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-11,
        atol=1e-11,
    )


def test_momentum_adjoint_is_minus_gradient():
    """
    Check explicitly that the momentum component is

        - G_h phi.
    """

    rng = np.random.default_rng(111)

    Nt = 2
    cell_shape = (3, 2, 2, 2, 2, 2)

    dt = 0.5
    h = 0.3

    phi = rng.standard_normal(
        (Nt,) + cell_shape
    )

    _, momentum_adj = continuity_adjoint(
        phi,
        dt,
        h,
        theta2=0.2,
        theta3=-0.4,
    )

    from invariant_mmot.differential_operators import (
        gradient_cell_to_faces,
    )

    for k in range(Nt):

        grad = gradient_cell_to_faces(
            phi[k],
            h,
        )

        for axis in range(6):

            assert np.allclose(
                momentum_adj[axis][k],
                -grad[axis],
            )