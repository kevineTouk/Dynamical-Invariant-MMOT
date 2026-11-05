import copy

import numpy as np

from invariant_mmot.primal import (
    extrapolate_phi,
    extrapolate_marginal_duals,
    solve_density_scalar,
    barycentric_proximal_update,
    terminal_marginal_dual_adjoint,
    primal_update,
)
from invariant_mmot.continuity import continuity_residual
from invariant_mmot.averaging_operators import time_average


# ============================================================
# HELPERS
# ============================================================


def rotate(v, angle):
    """Independent explicit rotation for reference calculations."""
    c = np.cos(angle)
    s = np.sin(angle)

    return np.stack(
        (
            c * v[..., 0] - s * v[..., 1],
            s * v[..., 0] + c * v[..., 1],
        ),
        axis=-1,
    )


def make_case():
    """Small split-primal state with a normalized initial delta."""
    nt = 2
    shape = (3,) * 6
    h = 0.5

    scalar_shape = (nt,) + shape

    rho = np.ones(
        (nt + 1,) + shape,
        dtype=float,
    )

    rho[0] = 0.0
    rho[(0,) + (1,) * 6] = h**-6

    momentum = []

    for axis in range(6):
        face_shape = list(shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (nt,) + tuple(face_shape),
                dtype=float,
            )
        )

    return dict(
        rho_old=rho,
        momentum_old=momentum,
        phi=np.zeros(scalar_shape),
        phi_previous=np.zeros(scalar_shape),
        psis=[
            np.zeros((3, 3))
            for _ in range(3)
        ],
        psis_previous=[
            np.zeros((3, 3))
            for _ in range(3)
        ],
        dt=0.5,
        h=h,
        theta2=0.7,
        theta3=-0.4,
        tau_rho=0.1,
        tau_m=0.2,
        r_old=time_average(rho),
        z_old=np.zeros(
            scalar_shape + (6,)
        ),
        eta=np.zeros(scalar_shape),
        eta_previous=np.zeros(scalar_shape),
        xi=np.zeros(
            scalar_shape + (6,)
        ),
        xi_previous=np.zeros(
            scalar_shape + (6,)
        ),
    )


# ============================================================
# DUAL EXTRAPOLATION
# ============================================================


def test_dual_extrapolation():
    current = np.arange(6.0).reshape(2, 3)
    previous = np.full_like(current, 0.25)

    expected = 2.0 * current - previous

    np.testing.assert_array_equal(
        extrapolate_phi(current, previous),
        expected,
    )

    result = extrapolate_marginal_duals(
        [current] * 3,
        [previous] * 3,
    )

    for value in result:
        np.testing.assert_array_equal(
            value,
            expected,
        )


# ============================================================
# SCALAR DENSITY SOLVE
# ============================================================


def test_density_linear_case_and_nonnegative_projection():
    old = np.array([-2.0, 0.0, 1.0])
    a = np.array([1.0, -1.0, 2.0])

    actual = solve_density_scalar(
        old,
        np.zeros(3),
        a,
        tau_rho=0.2,
        tau_m=0.3,
    )

    expected = np.maximum(
        old + 0.2 * a,
        0.0,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-14,
    )


def test_density_nonlinear_complementarity():
    old = np.array(
        [-100.0, -0.1, 0.0, 1.0]
    )

    B = np.array(
        [1.0, 2.0, 0.5, 3.0]
    )

    a = np.array(
        [0.0, 0.3, -0.2, 0.1]
    )

    tau_rho = 0.2
    tau_m = 0.3

    r = solve_density_scalar(
        old,
        B,
        a,
        tau_rho,
        tau_m,
    )

    F = (
        r
        - old
        - tau_rho * (
            a
            + B
            / (
                3.0
                * (r + 2.0 * tau_m / 3.0)**2
            )
        )
    )

    positive = r > 0.0

    assert np.any(positive)
    assert np.any(~positive)
    assert np.all(r >= 0.0)

    np.testing.assert_allclose(
        F[positive],
        0.0,
        atol=1e-11,
    )

    assert np.all(
        F[~positive] >= 0.0
    )


def test_density_invalid_inputs_and_insufficient_iterations():
    with np.testing.assert_raises(ValueError):
        solve_density_scalar(
            np.ones(1),
            -np.ones(1),
            np.zeros(1),
            0.2,
            0.3,
        )

    with np.testing.assert_raises(ValueError):
        solve_density_scalar(
            np.ones(1),
            np.ones(1),
            np.zeros(1),
            0.0,
            0.3,
        )

    with np.testing.assert_raises(RuntimeError):
        solve_density_scalar(
            np.zeros(1),
            np.ones(1),
            np.zeros(1),
            0.2,
            0.3,
            max_iter=1,
            tolerance=1e-14,
        )


# ============================================================
# BARYCENTRIC PROXIMAL MAP
# ============================================================


def test_proximal_positive_density_optimality_and_mean():
    rng = np.random.default_rng(71)

    r_input = (
        0.5 + rng.random((3, 7))
    )

    z_input = rng.normal(
        size=(3, 7, 6)
    )

    times = np.array(
        [1.0 / 6.0, 0.5, 5.0 / 6.0]
    )

    tau_rho = 0.2
    tau_m = 0.3

    theta2 = 0.8
    theta3 = -0.6

    r, z = barycentric_proximal_update(
        r_input,
        z_input,
        times,
        theta2,
        theta3,
        tau_rho,
        tau_m,
    )

    assert np.all(r > 0.0)

    for k, time in enumerate(times):
        b = [
            rotate(
                z_input[k, ..., 2*i:2*i+2],
                -time * theta,
            )
            for i, theta in enumerate(
                (0.0, theta2, theta3)
            )
        ]

        u = [
            rotate(
                z[k, ..., 2*i:2*i+2],
                -time * theta,
            )
            for i, theta in enumerate(
                (0.0, theta2, theta3)
            )
        ]

        mean_b = sum(b) / 3.0
        mean_u = sum(u) / 3.0

        np.testing.assert_allclose(
            mean_u,
            mean_b,
            atol=1e-12,
        )

        relative_squared = sum(
            np.sum(
                (block - mean_u)**2,
                axis=-1,
            )
            for block in u
        )

        density_residual = (
            (r[k] - r_input[k]) / tau_rho
            - relative_squared
            / (3.0 * r[k]**2)
        )

        np.testing.assert_allclose(
            density_residual,
            0.0,
            atol=1e-10,
        )

        for i in range(3):
            momentum_residual = (
                (u[i] - b[i]) / tau_m
                + 2.0 * (u[i] - mean_u)
                / (3.0 * r[k, ..., None])
            )

            np.testing.assert_allclose(
                momentum_residual,
                0.0,
                atol=1e-11,
            )


def test_proximal_zero_density_retains_common_moving_momentum():
    time = 0.5
    theta2 = 0.8
    theta3 = -0.6

    b = [
        np.array([[1.0, 2.0]]),
        np.array([[3.0, -1.0]]),
        np.array([[-2.0, 4.0]]),
    ]

    z_input = np.concatenate(
        [
            rotate(block, time * theta)
            for block, theta in zip(
                b,
                (0.0, theta2, theta3),
            )
        ],
        axis=-1,
    )[None]

    r, z = barycentric_proximal_update(
        np.array([[-100.0]]),
        z_input,
        np.array([time]),
        theta2,
        theta3,
        tau_rho=0.2,
        tau_m=0.3,
    )

    np.testing.assert_array_equal(
        r,
        0.0,
    )

    mean = sum(b) / 3.0

    for i, theta in enumerate(
        (0.0, theta2, theta3)
    ):
        moving_block = rotate(
            z[0, ..., 2*i:2*i+2],
            -time * theta,
        )

        np.testing.assert_allclose(
            moving_block,
            mean,
            atol=1e-12,
        )


def test_proximal_common_mode_does_not_increase_density():
    times = np.array([0.25, 0.75])

    v = np.array(
        [
            [1.0, -2.0],
            [3.0, 4.0],
        ]
    )

    z_input = np.stack(
        [
            np.concatenate(
                [
                    rotate(v, time * theta)
                    for theta in (
                        0.0,
                        0.7,
                        -0.4,
                    )
                ],
                axis=-1,
            )
            for time in times
        ]
    )

    r_input = np.array(
        [
            [1.0, 2.0],
            [-1.0, 0.0],
        ]
    )

    r, z = barycentric_proximal_update(
        r_input,
        z_input,
        times,
        theta2=0.7,
        theta3=-0.4,
        tau_rho=0.1,
        tau_m=0.2,
    )

    np.testing.assert_allclose(
        r,
        np.maximum(r_input, 0.0),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        z,
        z_input,
        atol=1e-12,
    )


# ============================================================
# TERMINAL MARGINAL ADJOINT
# ============================================================


def test_terminal_adjoint_is_broadcast_sum_in_spatial_l2():
    shape = (
        2, 3,
        3, 2,
        2, 4,
    )

    rng = np.random.default_rng(72)

    psis = [
        rng.normal(
            size=shape[2*i:2*i+2]
        )
        for i in range(3)
    ]

    expected = np.zeros(shape)

    for i, psi in enumerate(psis):
        broadcast_shape = [1] * 6

        broadcast_shape[
            2*i:2*i+2
        ] = psi.shape

        expected += psi.reshape(
            broadcast_shape
        )

    for h in (0.5, 1.0):
        actual = terminal_marginal_dual_adjoint(
            psis,
            shape,
            h,
        )

        np.testing.assert_allclose(
            actual,
            expected,
        )


# ============================================================
# COMPLETE SPLIT PRIMAL UPDATE
# ============================================================


def test_primal_zero_duals_preserve_state_and_shapes():
    case = make_case()

    (
        rho,
        momentum,
        r,
        z,
        phi_bar,
        psis_bar,
    ) = primal_update(**case)

    np.testing.assert_array_equal(
        rho,
        case["rho_old"],
    )

    np.testing.assert_array_equal(
        r,
        case["r_old"],
    )

    np.testing.assert_array_equal(
        z,
        case["z_old"],
    )

    np.testing.assert_array_equal(
        phi_bar,
        case["phi"],
    )

    for actual, old in zip(
        momentum,
        case["momentum_old"],
    ):
        assert actual.shape == old.shape

        np.testing.assert_array_equal(
            actual,
            old,
        )

    for psi in psis_bar:
        np.testing.assert_array_equal(
            psi,
            np.zeros((3, 3)),
        )


def test_terminal_duals_change_only_terminal_density_with_correct_sign():
    case = make_case()

    case["psis"] = [
        np.full((3, 3), value)
        for value in (
            0.1,
            0.2,
            0.3,
        )
    ]

    (
        rho,
        momentum,
        r,
        z,
        _,
        _,
    ) = primal_update(**case)

    np.testing.assert_array_equal(
        rho[:-1],
        case["rho_old"][:-1],
    )

    # psi_previous=0, hence sum_i psi_bar_i=1.2.
    np.testing.assert_allclose(
        rho[-1],
        1.0 - case["tau_rho"] * 1.2,
    )

    np.testing.assert_array_equal(
        r,
        case["r_old"],
    )

    np.testing.assert_array_equal(
        z,
        case["z_old"],
    )

    for component in momentum:
        np.testing.assert_array_equal(
            component,
            0.0,
        )


def test_eta_sign_extrapolation_and_time_endpoint_weights():
    case = make_case()

    case["eta"][0] = 0.2
    case["eta"][1] = 0.4

    case["eta_previous"][0] = 0.1
    case["eta_previous"][1] = 0.2

    rho, _, r, _, _, _ = primal_update(
        **case
    )

    # eta_bar=(0.3,0.6).
    # M_t^* eta_bar=(0.15,0.45,0.30).
    np.testing.assert_allclose(
        rho[1],
        1.0 + 0.1 * 0.45,
    )

    np.testing.assert_allclose(
        rho[2],
        1.0 + 0.1 * 0.30,
    )

    np.testing.assert_array_equal(
        rho[0],
        case["rho_old"][0],
    )

    expected_r = (
        case["r_old"]
        - 0.1 * (
            2.0 * case["eta"]
            - case["eta_previous"]
        )
    )

    np.testing.assert_allclose(
        r,
        expected_r,
    )


def test_xi_sign_extrapolation_and_auxiliary_proximal_input():
    case = make_case()

    case["xi"][..., 0] = 0.2
    case["xi_previous"][..., 0] = 0.1

    (
        rho,
        momentum,
        r,
        z,
        _,
        _,
    ) = primal_update(**case)

    np.testing.assert_allclose(
        momentum[0],
        0.2 * 0.3,
    )

    for component in momentum[1:]:
        np.testing.assert_array_equal(
            component,
            0.0,
        )

    xi_bar = (
        2.0 * case["xi"]
        - case["xi_previous"]
    )

    expected_r, expected_z = barycentric_proximal_update(
        case["r_old"],
        (
            case["z_old"]
            - case["tau_m"] * xi_bar
        ),
        np.array([0.25, 0.75]),
        theta2=0.7,
        theta3=-0.4,
        tau_rho=0.1,
        tau_m=0.2,
    )

    np.testing.assert_allclose(
        r,
        expected_r,
    )

    np.testing.assert_allclose(
        z,
        expected_z,
    )

    np.testing.assert_array_equal(
        rho,
        case["rho_old"],
    )


def test_continuity_dual_step_matches_lagrangian_directional_derivative():
    case = make_case()
    rng = np.random.default_rng(73)

    case["phi"] = (
        0.01
        * rng.normal(
            size=case["phi"].shape
        )
    )

    case["phi_previous"] = (
        0.01
        * rng.normal(
            size=case["phi"].shape
        )
    )

    (
        rho,
        momentum,
        _,
        _,
        phi_bar,
        _,
    ) = primal_update(**case)

    assert np.all(rho[1:] > 0.0)

    drho = rng.normal(
        size=rho.shape
    )

    drho[0] = 0.0

    dm = [
        rng.normal(size=value.shape)
        for value in momentum
    ]

    predicted = (
        np.sum(
            (case["rho_old"] - rho)
            * drho
        )
        / case["tau_rho"]
    )

    predicted += sum(
        np.sum(
            (old - new) * direction
        )
        / case["tau_m"]
        for old, new, direction in zip(
            case["momentum_old"],
            momentum,
            dm,
        )
    )

    def pairing(epsilon):
        perturbed_rho = (
            case["rho_old"]
            + epsilon * drho
        )

        perturbed_momentum = [
            old + epsilon * direction
            for old, direction in zip(
                case["momentum_old"],
                dm,
            )
        ]

        residual = continuity_residual(
            perturbed_rho,
            perturbed_momentum,
            case["dt"],
            case["h"],
            case["theta2"],
            case["theta3"],
        )

        return np.sum(
            residual * phi_bar
        )

    epsilon = 1e-4

    measured = (
        pairing(epsilon)
        - pairing(-epsilon)
    ) / (2.0 * epsilon)

    np.testing.assert_allclose(
        predicted,
        measured,
        rtol=1e-8,
        atol=1e-9,
    )


def test_primal_nonnegativity_initial_delta_and_no_input_mutation():
    case = make_case()
    rng = np.random.default_rng(74)

    for name in (
        "phi",
        "phi_previous",
        "eta",
        "eta_previous",
        "xi",
        "xi_previous",
    ):
        case[name] = rng.normal(
            size=case[name].shape
        )

    snapshot = copy.deepcopy(case)

    rho, _, r, _, _, _ = primal_update(
        **case
    )

    assert np.all(rho >= 0.0)
    assert np.all(r >= 0.0)

    np.testing.assert_array_equal(
        rho[0],
        snapshot["rho_old"][0],
    )

    np.testing.assert_allclose(
        np.sum(rho[0]) * case["h"]**6,
        1.0,
    )

    for key, value in snapshot.items():
        if isinstance(value, list):
            for before, after in zip(
                value,
                case[key],
            ):
                np.testing.assert_array_equal(
                    before,
                    after,
                )

        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(
                value,
                case[key],
            )


def test_primal_rejects_wrong_time_grid_and_auxiliary_shape():
    case = make_case()
    case["dt"] = 0.25

    with np.testing.assert_raises(ValueError):
        primal_update(**case)

    case = make_case()
    case["z_old"] = (
        case["z_old"][..., :5]
    )

    with np.testing.assert_raises(ValueError):
        primal_update(**case)


# ============================================================
# POSITIVE AUXILIARY DENSITY FLOOR
# ============================================================


def test_density_floor_linear_projection():
    old = np.array([-2.0, 0.0, 1.0])
    a = np.array([1.0, -1.0, 2.0])

    actual = solve_density_scalar(
        old,
        np.zeros(3),
        a,
        0.2,
        0.3,
        rho_floor=0.05,
    )

    np.testing.assert_array_equal(
        actual,
        np.maximum(old + 0.2 * a, 0.05),
    )


def test_density_floor_nonlinear_complementarity():
    old = np.array(
        [-100.0, -0.1, 0.0, 1.0]
    )

    B = np.array(
        [1.0, 2.0, 0.5, 3.0]
    )

    a = np.array(
        [0.0, 0.3, -0.2, 0.1]
    )

    floor = 0.05

    r = solve_density_scalar(
        old,
        B,
        a,
        0.2,
        0.3,
        rho_floor=floor,
    )

    F = (
        r
        - old
        - 0.2 * (
            a
            + B / (3.0 * (r + 0.2)**2)
        )
    )

    interior = r > floor

    assert np.any(interior)
    assert np.any(~interior)
    assert np.all(r >= floor)

    np.testing.assert_allclose(
        F[interior],
        0.0,
        atol=1e-11,
    )

    assert np.all(
        F[~interior] >= 0.0
    )


def test_positive_floor_coupled_proximal_kkt():
    """Check optimality at boundary and interior densities."""
    rng = np.random.default_rng(82)

    floor = 0.05

    r_input = np.array(
        [
            [-100.0, 0.5, 1.0],
            [-100.0, 0.2, 2.0],
        ]
    )

    z_input = rng.normal(
        size=r_input.shape + (6,)
    )

    times = np.array([0.25, 0.75])
    angles = (0.0, 0.7, -0.4)

    tau_rho = 0.2
    tau_m = 0.3

    r, z = barycentric_proximal_update(
        r_input,
        z_input,
        times,
        angles[1],
        angles[2],
        tau_rho,
        tau_m,
        rho_floor=floor,
    )

    assert np.all(r >= floor)
    assert np.any(r == floor)
    assert np.any(r > floor)

    for k, time in enumerate(times):
        b = [
            rotate(
                z_input[k, ..., 2*i:2*i+2],
                -time * angle,
            )
            for i, angle in enumerate(angles)
        ]

        u = [
            rotate(
                z[k, ..., 2*i:2*i+2],
                -time * angle,
            )
            for i, angle in enumerate(angles)
        ]

        mean_b = sum(b) / 3.0
        mean_u = sum(u) / 3.0

        np.testing.assert_allclose(
            mean_u,
            mean_b,
            atol=1e-12,
        )

        for bi, ui in zip(b, u):
            momentum_gradient = (
                (ui - bi) / tau_m
                + 2.0 * (ui - mean_u)
                / (3.0 * r[k, ..., None])
            )

            np.testing.assert_allclose(
                momentum_gradient,
                0.0,
                atol=1e-11,
            )

        numerator = sum(
            np.sum(
                (ui - mean_u)**2,
                axis=-1,
            )
            for ui in u
        )

        density_gradient = (
            (r[k] - r_input[k]) / tau_rho
            - numerator / (3.0 * r[k]**2)
        )

        interior = r[k] > floor

        np.testing.assert_allclose(
            density_gradient[interior],
            0.0,
            atol=1e-10,
        )

        assert np.all(
            density_gradient[~interior] >= -1e-10
        )

        assert np.all(
            np.isfinite(
                numerator / (3.0 * r[k])
            )
        )


def test_positive_floor_common_mode_preserved():
    times = np.array([0.25, 0.75])

    v = np.array(
        [
            [1.0, -2.0],
            [3.0, 4.0],
        ]
    )

    z_input = np.stack(
        [
            np.concatenate(
                [
                    rotate(v, time * angle)
                    for angle in (
                        0.0,
                        0.7,
                        -0.4,
                    )
                ],
                axis=-1,
            )
            for time in times
        ]
    )

    r_input = np.array(
        [
            [-1.0, 0.0],
            [0.2, 1.0],
        ]
    )

    r, z = barycentric_proximal_update(
        r_input,
        z_input,
        times,
        0.7,
        -0.4,
        0.1,
        0.2,
        rho_floor=0.05,
    )

    np.testing.assert_allclose(
        r,
        np.maximum(r_input, 0.05),
        atol=1e-12,
    )

    np.testing.assert_allclose(
        z,
        z_input,
        atol=1e-12,
    )


def test_primal_positive_floor_preserves_initial_delta_and_nodal_vacuum():
    case = make_case()

    case["rho_old"][1:] = 0.0
    case["r_old"][:] = 0.0

    before = copy.deepcopy(case)

    rho, momentum, r, z, _, _ = primal_update(
        **case,
        rho_floor=0.05,
    )

    np.testing.assert_array_equal(
        r,
        np.full_like(r, 0.05),
    )

    np.testing.assert_array_equal(
        rho,
        before["rho_old"],
    )

    assert np.count_nonzero(rho[0]) == 1

    np.testing.assert_allclose(
        case["h"]**6 * np.sum(rho[0]),
        1.0,
    )

    np.testing.assert_array_equal(
        z,
        0.0,
    )

    np.testing.assert_array_equal(
        case["r_old"],
        before["r_old"],
    )

    for actual, expected in zip(
        momentum,
        before["momentum_old"],
    ):
        np.testing.assert_array_equal(
            actual,
            expected,
        )


def test_rho_floor_validation_at_all_entry_points():
    for floor in (
        -0.1,
        np.nan,
        np.inf,
        [0.1, 0.2],
    ):
        with np.testing.assert_raises(ValueError):
            solve_density_scalar(
                np.zeros(1),
                np.ones(1),
                np.zeros(1),
                0.2,
                0.3,
                rho_floor=floor,
            )

        with np.testing.assert_raises(ValueError):
            barycentric_proximal_update(
                np.zeros((1, 1)),
                np.zeros((1, 1, 6)),
                np.array([0.5]),
                0.0,
                0.0,
                0.2,
                0.3,
                rho_floor=floor,
            )

        with np.testing.assert_raises(ValueError):
            primal_update(
                **make_case(),
                rho_floor=floor,
            )