import numpy as np
import pytest

from invariant_mmot.diagnostics import (
    main_variables_increment_norm,
    product_increment_norm,
)
from invariant_mmot.dual import apply_h1_operator


def make_state(Nt=3, cell_shape=(2, 2, 2, 2, 2, 2)):
    rho = np.zeros((Nt + 1,) + cell_shape)
    phi = np.zeros((Nt,) + cell_shape)

    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros((Nt,) + tuple(face_shape))
        )

    return rho, momentum, phi


def test_identical_states_have_zero_increment():
    rho, momentum, phi = make_state()

    value = main_variables_increment_norm(
        rho,
        momentum,
        phi,
        rho,
        momentum,
        phi,
        dt=1.0 / 3.0,
        h=0.5,
    )

    assert value == 0.0


def test_matches_existing_product_norm_with_zero_psi_increment():
    rng = np.random.default_rng(123)

    rho_old, momentum_old, phi_old = make_state()
    rho_new, momentum_new, phi_new = make_state()

    rho_old[:] = rng.standard_normal(rho_old.shape)
    rho_new[:] = rng.standard_normal(rho_new.shape)

    phi_old[:] = rng.standard_normal(phi_old.shape)
    phi_new[:] = rng.standard_normal(phi_new.shape)

    for old, new in zip(momentum_old, momentum_new):
        old[:] = rng.standard_normal(old.shape)
        new[:] = rng.standard_normal(new.shape)

    psis = [
        np.zeros((2, 2))
        for _ in range(3)
    ]

    dt = 1.0 / 3.0
    h = 0.5

    actual = main_variables_increment_norm(
        rho_old,
        momentum_old,
        phi_old,
        rho_new,
        momentum_new,
        phi_new,
        dt,
        h,
    )

    expected = product_increment_norm(
        rho_old,
        momentum_old,
        phi_old,
        psis,
        rho_new,
        momentum_new,
        phi_new,
        psis,
        dt,
        h,
    )

    assert np.isclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_phi_part_matches_h1_operator_quadratic_form():
    rng = np.random.default_rng(456)

    rho, momentum, phi_old = make_state()
    phi_new = rng.standard_normal(phi_old.shape)

    dt = 1.0 / 3.0
    h = 0.5

    value = main_variables_increment_norm(
        rho,
        momentum,
        phi_old,
        rho,
        momentum,
        phi_new,
        dt,
        h,
    )

    delta_phi = phi_new - phi_old

    expected_squared = (
        dt
        * h**6
        * np.sum(
            delta_phi
            * apply_h1_operator(delta_phi, dt, h)
        )
    )

    assert np.isclose(
        value**2,
        expected_squared,
        rtol=1e-12,
        atol=1e-12,
    )


def test_rejects_incorrect_momentum_shape():
    rho, momentum, phi = make_state()

    wrong_momentum = [
        component.copy()
        for component in momentum
    ]

    wrong_momentum[0] = np.zeros_like(phi)

    with pytest.raises(ValueError, match="Momentum component 0"):
        main_variables_increment_norm(
            rho,
            momentum,
            phi,
            rho,
            wrong_momentum,
            phi,
            dt=1.0 / 3.0,
            h=0.5,
        )