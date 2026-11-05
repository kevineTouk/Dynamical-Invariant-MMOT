import numpy as np

from invariant_mmot.marginals import (
    marginalize_terminal_density,
    marginal_adjoint,
    terminal_marginal_residuals,
)


def test_marginal_shapes():
    product_shape = (
        3, 3,
        4, 4,
        5, 5,
    )

    rho = np.ones(product_shape)

    h = 0.2

    mu1 = marginalize_terminal_density(
        rho,
        0,
        h,
    )

    mu2 = marginalize_terminal_density(
        rho,
        1,
        h,
    )

    mu3 = marginalize_terminal_density(
        rho,
        2,
        h,
    )

    assert mu1.shape == (3, 3)
    assert mu2.shape == (4, 4)
    assert mu3.shape == (5, 5)


def test_marginal_mass_is_preserved():
    """
    The mass of every marginal must equal
    the mass of the full joint density.
    """

    rng = np.random.default_rng(123)

    product_shape = (
        3, 3,
        3, 3,
        3, 3,
    )

    h = 0.4

    rho = rng.random(
        product_shape
    )

    joint_mass = (
        h**6
        * np.sum(rho)
    )

    for i in range(3):

        mu = marginalize_terminal_density(
            rho,
            i,
            h,
        )

        marginal_mass = (
            h**2
            * np.sum(mu)
        )

        assert np.allclose(
            joint_mass,
            marginal_mass,
            rtol=1e-12,
            atol=1e-12,
        )


def test_marginal_adjoint_identity():
    """
    Verify

        <T_i rho, psi>
        =
        <rho, T_i^* psi>

    using ordinary Euclidean array inner products.
    """

    rng = np.random.default_rng(456)

    product_shape = (
        3, 3,
        2, 2,
        4, 4,
    )

    h = 0.25

    rho = rng.standard_normal(
        product_shape
    )

    for i in range(3):

        mu = marginalize_terminal_density(
            rho,
            i,
            h,
        )

        psi = rng.standard_normal(
            mu.shape
        )

        lifted = marginal_adjoint(
            psi,
            i,
            product_shape,
            h,
        )

        lhs = np.sum(
            mu * psi
        )

        rhs = np.sum(
            rho * lifted
        )

        assert np.allclose(
            lhs,
            rhs,
            rtol=1e-12,
            atol=1e-12,
        )


def test_terminal_marginal_residuals_zero_for_matching_targets():
    rng = np.random.default_rng(789)

    product_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    h = 0.5

    rho = rng.random(
        product_shape
    )

    targets = [
        marginalize_terminal_density(
            rho,
            i,
            h,
        )
        for i in range(3)
    ]

    residuals = terminal_marginal_residuals(
        rho,
        targets,
        h,
    )

    for residual in residuals:
        assert np.allclose(
            residual,
            0.0,
        )


def test_three_marginals_have_same_total_mass():
    rng = np.random.default_rng(321)

    product_shape = (
        3, 3,
        3, 3,
        3, 3,
    )

    h = 0.3

    rho = rng.random(
        product_shape
    )

    masses = []

    for i in range(3):
        mu = marginalize_terminal_density(
            rho,
            i,
            h,
        )

        masses.append(
            h**2 * np.sum(mu)
        )

    assert np.allclose(
        masses[0],
        masses[1],
    )

    assert np.allclose(
        masses[1],
        masses[2],
    )