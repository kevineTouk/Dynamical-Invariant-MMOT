import numpy as np

from invariant_mmot.diagnostics import (
    product_increment_norm,
    kinetic_action,
)


def make_zero_momentum(Nt, cell_shape):
    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (Nt,) + tuple(face_shape),
                dtype=float,
            )
        )

    return momentum


def make_constant_momentum(
    Nt,
    cell_shape,
    value,
):
    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            value
            * np.ones(
                (Nt,) + tuple(face_shape),
                dtype=float,
            )
        )

    return momentum


def make_zero_psis(cell_shape):
    return [
        np.zeros(
            (
                cell_shape[0],
                cell_shape[1],
            ),
            dtype=float,
        ),
        np.zeros(
            (
                cell_shape[2],
                cell_shape[3],
            ),
            dtype=float,
        ),
        np.zeros(
            (
                cell_shape[4],
                cell_shape[5],
            ),
            dtype=float,
        ),
    ]


def test_product_increment_norm_zero():
    """
    Identical consecutive iterates must give
    zero product-space increment norm.
    """

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    rho = np.ones(
        (Nt + 1,) + cell_shape,
        dtype=float,
    )

    momentum = make_zero_momentum(
        Nt,
        cell_shape,
    )

    phi = np.zeros(
        (Nt,) + cell_shape,
        dtype=float,
    )

    psis = make_zero_psis(
        cell_shape
    )

    result = product_increment_norm(
        rho,
        momentum,
        phi,
        psis,
        rho.copy(),
        [
            component.copy()
            for component in momentum
        ],
        phi.copy(),
        [
            psi.copy()
            for psi in psis
        ],
        dt=0.5,
        h=1.0,
    )

    assert np.allclose(
        result,
        0.0,
    )


def test_product_increment_norm_density_only():
    """
    If only rho changes by a constant amount c,
    verify the expected weighted L2 norm.
    """

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    dt = 0.5
    h = 1.0
    c = 2.0

    rho_old = np.zeros(
        (Nt + 1,) + cell_shape,
        dtype=float,
    )

    rho_new = (
        rho_old + c
    )

    momentum = make_zero_momentum(
        Nt,
        cell_shape,
    )

    phi = np.zeros(
        (Nt,) + cell_shape,
        dtype=float,
    )

    psis = make_zero_psis(
        cell_shape
    )

    result = product_increment_norm(
        rho_old,
        momentum,
        phi,
        psis,
        rho_new,
        momentum,
        phi,
        psis,
        dt,
        h,
    )

    expected_squared = (
        dt
        * h**6
        * np.sum(
            (rho_new - rho_old) ** 2
        )
    )

    expected = np.sqrt(
        expected_squared
    )

    assert np.allclose(
        result,
        expected,
    )


def test_product_increment_norm_psi_only():
    """
    If only one terminal marginal dual changes,
    verify the h^2 weighting.
    """

    Nt = 1

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    dt = 1.0
    h = 0.5

    rho = np.zeros(
        (Nt + 1,) + cell_shape,
        dtype=float,
    )

    momentum = make_zero_momentum(
        Nt,
        cell_shape,
    )

    phi = np.zeros(
        (Nt,) + cell_shape,
        dtype=float,
    )

    psis_old = make_zero_psis(
        cell_shape
    )

    psis_new = [
        psi.copy()
        for psi in psis_old
    ]

    psis_new[0] = (
        np.ones_like(
            psis_new[0]
        )
    )

    result = product_increment_norm(
        rho,
        momentum,
        phi,
        psis_old,
        rho,
        momentum,
        phi,
        psis_new,
        dt,
        h,
    )

    expected_squared = (
        h**2
        * np.sum(
            psis_new[0] ** 2
        )
    )

    expected = np.sqrt(
        expected_squared
    )

    assert np.allclose(
        result,
        expected,
    )


def test_product_increment_norm_phi_constant():
    """
    A constant phi increment has zero derivative
    contribution, so only its L2 part remains.
    """

    Nt = 3

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    dt = 0.25
    h = 0.5

    rho = np.zeros(
        (Nt + 1,) + cell_shape,
        dtype=float,
    )

    momentum = make_zero_momentum(
        Nt,
        cell_shape,
    )

    phi_old = np.zeros(
        (Nt,) + cell_shape,
        dtype=float,
    )

    phi_new = (
        2.0
        * np.ones_like(
            phi_old
        )
    )

    psis = make_zero_psis(
        cell_shape
    )

    result = product_increment_norm(
        rho,
        momentum,
        phi_old,
        psis,
        rho,
        momentum,
        phi_new,
        psis,
        dt,
        h,
    )

    expected_squared = (
        dt
        * h**6
        * np.sum(
            phi_new**2
        )
    )

    expected = np.sqrt(
        expected_squared
    )

    assert np.allclose(
        result,
        expected,
    )


def test_product_increment_norm_positive():
    """
    A genuinely nonzero full increment must have
    strictly positive norm.
    """

    rng = np.random.default_rng(
        1234
    )

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    rho_old = rng.random(
        (Nt + 1,) + cell_shape
    )

    rho_new = rng.random(
        (Nt + 1,) + cell_shape
    )

    momentum_old = make_zero_momentum(
        Nt,
        cell_shape,
    )

    momentum_new = []

    for axis in range(6):
        momentum_new.append(
            rng.standard_normal(
                momentum_old[axis].shape
            )
        )

    phi_old = rng.standard_normal(
        (Nt,) + cell_shape
    )

    phi_new = rng.standard_normal(
        (Nt,) + cell_shape
    )

    psis_old = make_zero_psis(
        cell_shape
    )

    psis_new = [
        rng.standard_normal(
            psi.shape
        )
        for psi in psis_old
    ]

    result = product_increment_norm(
        rho_old,
        momentum_old,
        phi_old,
        psis_old,
        rho_new,
        momentum_new,
        phi_new,
        psis_new,
        dt=0.5,
        h=1.0,
    )

    assert result > 0.0


def test_kinetic_action_zero_momentum():
    """
    Zero momentum must give zero kinetic action.
    """

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    rho = np.ones(
        (Nt + 1,) + cell_shape,
        dtype=float,
    )

    momentum = make_zero_momentum(
        Nt,
        cell_shape,
    )

    action = kinetic_action(
        rho,
        momentum,
        dt=0.5,
        h=1.0,
    )

    assert np.allclose(
        action,
        0.0,
    )


def test_kinetic_action_nonnegative():
    rng = np.random.default_rng(
        5678
    )

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    rho = (
        0.5
        + rng.random(
            (Nt + 1,) + cell_shape
        )
    )

    momentum = []

    for axis in range(6):

        face_shape = list(
            cell_shape
        )

        face_shape[axis] -= 1

        momentum.append(
            rng.standard_normal(
                (Nt,) + tuple(
                    face_shape
                )
            )
        )

    action = kinetic_action(
        rho,
        momentum,
        dt=0.5,
        h=1.0,
    )

    assert action >= 0.0


def test_kinetic_action_constant_state():
    """
    For rho = constant and m = constant,
    compute the discrete action explicitly.
    """

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    dt = 0.5
    h = 1.0

    rho_value = 2.0
    momentum_value = 3.0

    rho = (
        rho_value
        * np.ones(
            (Nt + 1,) + cell_shape,
            dtype=float,
        )
    )

    momentum = make_constant_momentum(
        Nt,
        cell_shape,
        momentum_value,
    )

    action = kinetic_action(
        rho,
        momentum,
        dt,
        h,
    )

    total_face_entries = sum(
        component.size
        for component in momentum
    )

    expected = (
        0.5
        * dt
        * h**6
        * total_face_entries
        * (
            momentum_value**2
            / rho_value
        )
    )

    assert np.allclose(
        action,
        expected,
    )


def test_kinetic_action_quadratic_in_momentum():
    """
    Scaling momentum by alpha must scale the
    kinetic action by alpha^2.
    """

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    rho = (
        2.0
        * np.ones(
            (Nt + 1,) + cell_shape,
            dtype=float,
        )
    )

    momentum = make_constant_momentum(
        Nt,
        cell_shape,
        value=1.5,
    )

    alpha = 3.0

    scaled_momentum = [
        alpha * component
        for component in momentum
    ]

    action = kinetic_action(
        rho,
        momentum,
        dt=0.5,
        h=1.0,
    )

    action_scaled = kinetic_action(
        rho,
        scaled_momentum,
        dt=0.5,
        h=1.0,
    )

    assert np.allclose(
        action_scaled,
        alpha**2 * action,
    )


def test_kinetic_action_inverse_in_density():
    """
    For a constant positive density, doubling rho
    while keeping m fixed must divide the action by 2.
    """

    Nt = 2

    cell_shape = (
        2, 2,
        2, 2,
        2, 2,
    )

    rho = np.ones(
        (Nt + 1,) + cell_shape,
        dtype=float,
    )

    momentum = make_constant_momentum(
        Nt,
        cell_shape,
        value=2.0,
    )

    action = kinetic_action(
        rho,
        momentum,
        dt=0.5,
        h=1.0,
    )

    action_double_density = kinetic_action(
        2.0 * rho,
        momentum,
        dt=0.5,
        h=1.0,
    )

    assert np.allclose(
        action_double_density,
        0.5 * action,
    )