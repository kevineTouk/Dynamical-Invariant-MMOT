import copy

import numpy as np

from invariant_mmot.dual import (
    dual_time_gradient,
    dual_time_gradient_adjoint,
    apply_h1_operator,
    solve_h1_increment,
    marginal_dual_update,
    continuity_dual_update,
    auxiliary_dual_update,
    dual_update,
)
from invariant_mmot.continuity import (
    continuity_residual,
)
from invariant_mmot.marginals import (
    marginalize_terminal_density,
)
from invariant_mmot.averaging_operators import (
    time_average,
    center_momentum_to_cells,
)


# ============================================================
# HELPERS
# ============================================================


def make_case(nt=2):
    """
    Synthetic state for testing individual dual updates.

    The constant density is chosen to make zero-residual
    cases explicit; this is not a solver initialization.
    """
    shape = (3,) * 6
    h = 0.5

    rho = np.ones(
        (nt + 1,) + shape
    )

    momentum = []

    for axis in range(6):
        face_shape = list(shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (nt,) + tuple(face_shape)
            )
        )

    scalar_shape = (nt,) + shape

    targets = [
        marginalize_terminal_density(
            rho[-1],
            i,
            h,
        )
        for i in range(3)
    ]

    return dict(
        phi=np.zeros(scalar_shape),
        psis=[
            np.zeros((3, 3))
            for _ in range(3)
        ],
        rho=rho,
        momentum=momentum,
        target_marginals=targets,
        dt=1.0 / nt,
        h=h,
        theta2=0.0,
        theta3=0.0,
        tau_phi=0.2,
        eta=np.zeros(scalar_shape),
        xi=np.zeros(
            scalar_shape + (6,)
        ),
        r=time_average(rho),
        z=np.zeros(
            scalar_shape + (6,)
        ),
    )


def auxiliary_step(case):
    """Call the auxiliary update using a complete test case."""
    names = (
        "eta",
        "xi",
        "rho",
        "momentum",
        "r",
        "z",
        "tau_phi",
    )

    return auxiliary_dual_update(
        **{
            name: case[name]
            for name in names
        }
    )


# ============================================================
# TEMPORAL OPERATORS
# ============================================================


def test_dual_time_gradient_values():
    phi = np.array(
        [
            [1.0, 2.0],
            [2.0, 4.0],
            [4.0, 8.0],
        ]
    )

    expected = np.array(
        [
            [2.0, 4.0],
            [4.0, 8.0],
        ]
    )

    np.testing.assert_allclose(
        dual_time_gradient(phi, 0.5),
        expected,
    )


def test_dual_time_gradient_adjoint_identity():
    rng = np.random.default_rng(101)

    for nt in (1, 2, 4):
        phi = rng.normal(
            size=(nt, 3, 2)
        )

        v = rng.normal(
            size=(nt - 1, 3, 2)
        )

        lhs = np.sum(
            dual_time_gradient(phi, 0.2)
            * v
        )

        rhs = np.sum(
            phi
            * dual_time_gradient_adjoint(
                v,
                nt,
                0.2,
            )
        )

        np.testing.assert_allclose(
            lhs,
            rhs,
            rtol=1e-12,
            atol=1e-12,
        )


# ============================================================
# H1 OPERATOR AND LINEAR SOLVE
# ============================================================


def test_h1_zero_and_constant_fields():
    for nt in (1, 3):
        phi = np.zeros(
            (nt,) + (2,) * 6
        )

        np.testing.assert_array_equal(
            apply_h1_operator(
                phi,
                0.5,
                0.7,
            ),
            phi,
        )

        phi.fill(3.5)

        np.testing.assert_allclose(
            apply_h1_operator(
                phi,
                0.5,
                0.7,
            ),
            phi,
        )


def test_h1_symmetry_and_energy_identity():
    rng = np.random.default_rng(102)

    nt = 3
    dt = 0.3
    h = 0.7

    u = rng.normal(
        size=(nt,) + (3,) * 6
    )

    v = rng.normal(
        size=u.shape
    )

    Au = apply_h1_operator(u, dt, h)
    Av = apply_h1_operator(v, dt, h)

    np.testing.assert_allclose(
        np.sum(u * Av),
        np.sum(Au * v),
        rtol=1e-12,
        atol=1e-10,
    )

    expected = (
        np.sum(u * u)
        + np.sum(
            (
                np.diff(u, axis=0)
                / dt
            )**2
        )
    )

    for axis in range(1, 7):
        expected += np.sum(
            (
                np.diff(u, axis=axis)
                / h
            )**2
        )

    np.testing.assert_allclose(
        np.sum(u * Au),
        expected,
        rtol=1e-12,
    )

    assert expected > 0.0


def test_h1_increment_zero_residual():
    residual = np.zeros(
        (2,) + (3,) * 6
    )

    delta, info = solve_h1_increment(
        residual,
        tau_phi=0.2,
        dt=0.5,
        h=0.5,
    )

    np.testing.assert_array_equal(
        delta,
        0.0,
    )

    assert info["converged"]
    assert info["iterations"] == 0
    assert info["relative_residual"] == 0.0


def test_h1_increment_solves_linear_system():
    rng = np.random.default_rng(103)

    for nt in (1, 2):
        residual = rng.normal(
            size=(nt,) + (3,) * 6
        )

        delta, info = solve_h1_increment(
            residual,
            tau_phi=0.15,
            dt=1.0 / nt,
            h=0.5,
            tolerance=1e-12,
            max_iter=500,
        )

        assert info["converged"]

        lhs = apply_h1_operator(
            delta,
            1.0 / nt,
            0.5,
        )

        np.testing.assert_allclose(
            lhs,
            0.15 * residual,
            rtol=1e-9,
            atol=1e-10,
        )


# ============================================================
# TERMINAL MARGINAL DUALS
# ============================================================


def test_marginal_dual_zero_residual():
    case = make_case()
    rng = np.random.default_rng(104)

    psis = [
        rng.normal(size=psi.shape)
        for psi in case["psis"]
    ]

    new, residuals = marginal_dual_update(
        psis,
        case["rho"][-1],
        case["target_marginals"],
        case["h"],
        tau_phi=0.2,
    )

    for old, value, residual in zip(
        psis,
        new,
        residuals,
    ):
        np.testing.assert_array_equal(
            value,
            old,
        )

        np.testing.assert_array_equal(
            residual,
            0.0,
        )


def test_marginal_update_sign_and_quadrature():
    case = make_case()

    case["target_marginals"] = [
        0.5 * mu
        for mu in case["target_marginals"]
    ]

    new, residuals = marginal_dual_update(
        case["psis"],
        case["rho"][-1],
        case["target_marginals"],
        case["h"],
        case["tau_phi"],
    )

    # Four integrated axes, each with three cells of width h.
    expected_residual = (
        0.5 * (3.0 * case["h"])**4
    )

    for value, residual in zip(
        new,
        residuals,
    ):
        np.testing.assert_allclose(
            residual,
            expected_residual,
        )

        np.testing.assert_allclose(
            value,
            case["tau_phi"] * expected_residual,
        )

        assert np.all(value > 0.0)


# ============================================================
# CONTINUITY DUAL
# ============================================================


def test_continuity_dual_zero_residual():
    case = make_case()
    case["phi"].fill(0.7)

    (
        new,
        residual,
        delta,
        info,
    ) = continuity_dual_update(
        case["phi"],
        case["rho"],
        case["momentum"],
        case["dt"],
        case["h"],
        theta2=0.0,
        theta3=0.0,
        tau_phi=case["tau_phi"],
    )

    np.testing.assert_array_equal(
        new,
        case["phi"],
    )

    np.testing.assert_array_equal(
        residual,
        0.0,
    )

    np.testing.assert_array_equal(
        delta,
        0.0,
    )

    assert info["converged"]


def test_continuity_dual_residual_and_linear_equation():
    case = make_case()
    rng = np.random.default_rng(105)

    case["rho"] = (
        0.5 + rng.random(case["rho"].shape)
    )

    case["phi"] = rng.normal(
        size=case["phi"].shape
    )

    for component in case["momentum"]:
        component[:] = rng.normal(
            size=component.shape
        )

    (
        new,
        residual,
        delta,
        info,
    ) = continuity_dual_update(
        case["phi"],
        case["rho"],
        case["momentum"],
        case["dt"],
        case["h"],
        theta2=0.4,
        theta3=-0.3,
        tau_phi=case["tau_phi"],
        cg_tolerance=1e-12,
        cg_max_iter=500,
    )

    expected = continuity_residual(
        case["rho"],
        case["momentum"],
        case["dt"],
        case["h"],
        theta2=0.4,
        theta3=-0.3,
    )

    np.testing.assert_allclose(
        residual,
        expected,
    )

    np.testing.assert_allclose(
        new,
        case["phi"] + delta,
    )

    np.testing.assert_allclose(
        apply_h1_operator(
            delta,
            case["dt"],
            case["h"],
        ),
        case["tau_phi"] * residual,
        rtol=1e-9,
        atol=1e-9,
    )

    assert info["converged"]


# ============================================================
# AUXILIARY CONSTRAINT DUALS
# ============================================================


def test_auxiliary_zero_residuals_preserve_nonzero_duals():
    case = make_case()
    rng = np.random.default_rng(106)

    case["eta"] = rng.normal(
        size=case["eta"].shape
    )

    case["xi"] = rng.normal(
        size=case["xi"].shape
    )

    for component in case["momentum"]:
        component[:] = rng.normal(
            size=component.shape
        )

    case["z"] = center_momentum_to_cells(
        case["momentum"],
        case["rho"].shape[1:],
    )

    eta, xi, rr, zr = auxiliary_step(case)

    np.testing.assert_array_equal(
        eta,
        case["eta"],
    )

    np.testing.assert_array_equal(
        xi,
        case["xi"],
    )

    np.testing.assert_array_equal(rr, 0.0)
    np.testing.assert_array_equal(zr, 0.0)


def test_auxiliary_residual_signs_and_time_averaging():
    case = make_case()

    case["rho"][0] = 1.0
    case["rho"][1] = 3.0
    case["rho"][2] = 7.0

    case["r"][0] = 2.25
    case["r"][1] = 4.5

    case["z"].fill(-0.5)
    case["eta"].fill(0.7)
    case["xi"].fill(-0.2)

    eta, xi, rr, zr = auxiliary_step(case)

    # M_t rho = (2, 5), hence r-M_t rho = (0.25, -0.5).
    np.testing.assert_allclose(
        rr[0],
        0.25,
    )

    np.testing.assert_allclose(
        rr[1],
        -0.5,
    )

    np.testing.assert_allclose(
        eta[0],
        0.7 + 0.2 * 0.25,
    )

    np.testing.assert_allclose(
        eta[1],
        0.7 - 0.2 * 0.5,
    )

    np.testing.assert_allclose(
        zr,
        -0.5,
    )

    np.testing.assert_allclose(
        xi,
        -0.3,
    )


def test_auxiliary_collocation_boundary_weights():
    case = make_case()

    case["momentum"][0].fill(2.0)

    eta, xi, rr, zr = auxiliary_step(case)

    # Along spatial axis 0:
    # C_h m component 0 = [1, 2, 1].
    expected = np.broadcast_to(
        np.array(
            [1.0, 2.0, 1.0]
        ).reshape(
            1, 3, 1, 1, 1, 1, 1
        ),
        case["r"].shape,
    )

    np.testing.assert_allclose(
        zr[..., 0],
        -expected,
    )

    np.testing.assert_allclose(
        xi[..., 0],
        -case["tau_phi"] * expected,
    )

    np.testing.assert_array_equal(
        zr[..., 1:],
        0.0,
    )

    np.testing.assert_array_equal(eta, 0.0)
    np.testing.assert_array_equal(rr, 0.0)


def test_auxiliary_validation():
    for name in (
        "eta",
        "xi",
        "r",
        "z",
    ):
        case = make_case()
        case[name] = case[name][:-1]

        with np.testing.assert_raises(ValueError):
            auxiliary_step(case)

    for step in (
        0.0,
        -1.0,
        np.nan,
    ):
        case = make_case()
        case["tau_phi"] = step

        with np.testing.assert_raises(ValueError):
            auxiliary_step(case)

    case = make_case()
    case["z"].flat[0] = np.nan

    with np.testing.assert_raises(ValueError):
        auxiliary_step(case)


# ============================================================
# COMPLETE SPLIT DUAL UPDATE
# ============================================================


def test_complete_dual_zero_residuals():
    case = make_case(nt=1)

    case["phi"].fill(0.1)
    case["eta"].fill(0.2)
    case["xi"].fill(-0.3)

    for psi in case["psis"]:
        psi.fill(0.4)

    (
        phi,
        psis,
        eta,
        xi,
        diagnostics,
    ) = dual_update(**case)

    for value, name in (
        (phi, "phi"),
        (eta, "eta"),
        (xi, "xi"),
    ):
        np.testing.assert_array_equal(
            value,
            case[name],
        )

    for value, old in zip(
        psis,
        case["psis"],
    ):
        np.testing.assert_array_equal(
            value,
            old,
        )

    for key in (
        "continuity_residual",
        "density_link_residual",
        "momentum_link_residual",
        "delta_phi",
    ):
        np.testing.assert_array_equal(
            diagnostics[key],
            0.0,
        )

    for residual in diagnostics["marginal_residuals"]:
        np.testing.assert_array_equal(
            residual,
            0.0,
        )

    assert diagnostics["cg"]["converged"]


def test_complete_dual_matches_independent_block_updates_and_shapes():
    case = make_case()
    rng = np.random.default_rng(107)

    case["rho"] = (
        0.5 + rng.random(case["rho"].shape)
    )

    for name in (
        "phi",
        "eta",
        "xi",
        "r",
        "z",
    ):
        case[name] = rng.normal(
            size=case[name].shape
        )

    for component in case["momentum"]:
        component[:] = rng.normal(
            size=component.shape
        )

    case["theta2"] = 0.4
    case["theta3"] = -0.3

    (
        phi,
        psis,
        eta,
        xi,
        diagnostics,
    ) = dual_update(**case)

    (
        expected_phi,
        continuity,
        delta,
        info,
    ) = continuity_dual_update(
        case["phi"],
        case["rho"],
        case["momentum"],
        case["dt"],
        case["h"],
        case["theta2"],
        case["theta3"],
        case["tau_phi"],
    )

    (
        expected_psis,
        marginal_residuals,
    ) = marginal_dual_update(
        case["psis"],
        case["rho"][-1],
        case["target_marginals"],
        case["h"],
        case["tau_phi"],
    )

    (
        expected_eta,
        expected_xi,
        density_link,
        momentum_link,
    ) = auxiliary_step(case)

    pairs = (
        (phi, expected_phi),
        (eta, expected_eta),
        (xi, expected_xi),
        (
            diagnostics["continuity_residual"],
            continuity,
        ),
        (
            diagnostics["delta_phi"],
            delta,
        ),
        (
            diagnostics["density_link_residual"],
            density_link,
        ),
        (
            diagnostics["momentum_link_residual"],
            momentum_link,
        ),
    )

    for actual, expected in pairs:
        assert actual.shape == expected.shape

        np.testing.assert_allclose(
            actual,
            expected,
        )

    for actual, expected in zip(
        psis,
        expected_psis,
    ):
        assert actual.shape == expected.shape

        np.testing.assert_allclose(
            actual,
            expected,
        )

    for actual, expected in zip(
        diagnostics["marginal_residuals"],
        marginal_residuals,
    ):
        np.testing.assert_allclose(
            actual,
            expected,
        )

    assert diagnostics["cg"] == info


def test_complete_dual_does_not_mutate_inputs():
    case = make_case()
    rng = np.random.default_rng(108)

    for name in (
        "phi",
        "eta",
        "xi",
        "r",
        "z",
    ):
        case[name] = rng.normal(
            size=case[name].shape
        )

    before = copy.deepcopy(case)

    dual_update(**case)

    for key, value in before.items():
        if isinstance(value, list):
            for old, new in zip(
                value,
                case[key],
            ):
                np.testing.assert_array_equal(
                    old,
                    new,
                )

        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(
                value,
                case[key],
            )