import copy

import numpy as np

from invariant_mmot.skew_update import (
    build_1d_cell_coordinates,
    build_1d_face_coordinates,
    compute_skew_moment,
    build_skew_drift_derivative_faces,
    compute_discrete_theta_derivative,
    compute_discrete_skew_signal,
    compute_action_theta_derivatives,
    update_one_theta,
    update_skew_parameters,
    skew_angles_degrees,
)
from invariant_mmot.continuity import (
    continuity_residual,
    build_rotation_drift_faces,
)


# ============================================================
# HELPERS
# ============================================================


def make_case():
    rng = np.random.default_rng(301)
    shape = (3,) * 6

    return dict(
        rho=0.5 + rng.random((3,) + shape),
        phi=rng.normal(size=(2,) + shape),
        r=0.5 + rng.random((2,) + shape),
        z=rng.normal(size=(2,) + shape + (6,)),
        theta2=0.7,
        theta3=-0.4,
        dt=0.5,
        h=0.5,
        tau_E=0.01,
    )


def action(case, angles):
    """Independent pairwise action calculation."""
    total = 0.0

    for k in range(case["r"].shape[0]):
        time = (k + 0.5) * case["dt"]
        blocks = []

        for i, theta in enumerate(
            (0.0, *angles)
        ):
            x = case["z"][k, ..., 2*i]
            y = case["z"][k, ..., 2*i+1]

            cosine = np.cos(time * theta)
            sine = np.sin(time * theta)

            blocks.append(
                np.stack(
                    (
                        cosine * x + sine * y,
                        -sine * x + cosine * y,
                    ),
                    axis=-1,
                )
            )

        numerator = (
            sum(
                np.sum(
                    (blocks[i] - blocks[j])**2,
                    axis=-1,
                )
                for i, j in (
                    (0, 1),
                    (0, 2),
                    (1, 2),
                )
            )
            / 9.0
        )

        total += np.sum(
            numerator / case["r"][k]
        )

    return (
        case["dt"] * case["h"]**6 * total
    )


def continuity_pairing(case, angles):
    momentum = []

    for axis in range(6):
        shape = list(
            case["rho"].shape[1:]
        )
        shape[axis] -= 1

        momentum.append(
            np.zeros(
                (2,) + tuple(shape)
            )
        )

    residual = continuity_residual(
        case["rho"],
        momentum,
        case["dt"],
        case["h"],
        *angles,
    )

    return (
        case["dt"]
        * case["h"]**6
        * np.sum(
            case["phi"] * residual
        )
    )


def finite_difference(function, angles, index):
    epsilon = 1e-5

    plus = list(angles)
    minus = list(angles)

    plus[index] += epsilon
    minus[index] -= epsilon

    return (
        function(plus) - function(minus)
    ) / (2.0 * epsilon)


# ============================================================
# COORDINATES AND DRIFT
# ============================================================


def test_coordinates_and_degrees():
    np.testing.assert_allclose(
        build_1d_cell_coordinates(5, 0.4),
        [-0.8, -0.4, 0.0, 0.4, 0.8],
    )

    np.testing.assert_allclose(
        build_1d_face_coordinates(5, 0.4),
        [-0.6, -0.2, 0.2, 0.6],
    )

    np.testing.assert_allclose(
        skew_angles_degrees(
            np.pi / 6.0,
            -np.pi / 4.0,
        ),
        (30.0, -45.0),
    )


def test_drift_derivative_faces():
    for index, angles in (
        (1, (1.0, 0.0)),
        (2, (0.0, 1.0)),
    ):
        actual = build_skew_drift_derivative_faces(
            (3,) * 6,
            0.5,
            index,
        )

        expected = build_rotation_drift_faces(
            (3,) * 6,
            0.5,
            *angles,
        )

        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)


# ============================================================
# FINITE-DIFFERENCE DERIVATIVE CHECKS
# ============================================================


def test_continuity_derivatives_match_finite_differences():
    case = make_case()

    angles = (
        case["theta2"],
        case["theta3"],
    )

    for j, index in enumerate((1, 2)):
        derivative = compute_discrete_theta_derivative(
            case["rho"],
            case["phi"],
            index,
            case["dt"],
            case["h"],
        )

        measured = finite_difference(
            lambda a: continuity_pairing(case, a),
            angles,
            j,
        )

        np.testing.assert_allclose(
            derivative,
            measured,
            rtol=1e-7,
            atol=1e-9,
        )

        signal = compute_discrete_skew_signal(
            case["rho"],
            case["phi"],
            index,
            case["dt"],
            case["h"],
        )

        np.testing.assert_allclose(
            signal,
            -0.5 * derivative,
        )


def test_action_derivatives_match_independent_pairwise_finite_differences():
    case = make_case()

    angles = (
        case["theta2"],
        case["theta3"],
    )

    actual = compute_action_theta_derivatives(
        case["r"],
        case["z"],
        *angles,
        case["dt"],
        case["h"],
    )

    for j in range(2):
        measured = finite_difference(
            lambda a: action(case, a),
            angles,
            j,
        )

        np.testing.assert_allclose(
            actual[j],
            measured,
            rtol=1e-7,
            atol=1e-9,
        )


def test_total_derivatives_match_full_lagrangian_finite_differences():
    case = make_case()

    angles = (
        case["theta2"],
        case["theta3"],
    )

    _, _, diagnostics = update_skew_parameters(
        **case
    )

    for j in range(2):
        measured = finite_difference(
            lambda a: (
                action(case, a)
                + continuity_pairing(case, a)
            ),
            angles,
            j,
        )

        np.testing.assert_allclose(
            diagnostics[f"derivative{j+2}"],
            measured,
            rtol=1e-7,
            atol=1e-9,
        )


# ============================================================
# CONTRIBUTIONS AND UPDATE CONVENTION
# ============================================================


def test_zero_phi_does_not_remove_action_contribution():
    case = make_case()
    case["phi"].fill(0.0)

    new2, new3, diagnostics = update_skew_parameters(
        **case
    )

    assert (
        abs(diagnostics["action_derivative2"])
        + abs(diagnostics["action_derivative3"])
        > 1e-6
    )

    for index, new in (
        (2, new2),
        (3, new3),
    ):
        assert (
            diagnostics[
                f"continuity_derivative{index}"
            ]
            == 0.0
        )

        expected = (
            case[f"theta{index}"]
            - 0.5
            * case["tau_E"]
            * diagnostics[
                f"action_derivative{index}"
            ]
        )

        np.testing.assert_allclose(
            new,
            expected,
        )


def test_zero_momentum_reduces_to_continuity_update():
    case = make_case()
    case["z"].fill(0.0)

    _, _, diagnostics = update_skew_parameters(
        **case
    )

    for index in (2, 3):
        assert (
            diagnostics[f"action_derivative{index}"]
            == 0.0
        )

        S = compute_skew_moment(
            case["rho"],
            case["phi"],
            index - 1,
            case["dt"],
            case["h"],
        )

        np.testing.assert_allclose(
            diagnostics[f"signal{index}"],
            0.5 * (S[1, 0] - S[0, 1]),
        )


def test_update_metric_formula_and_no_mutation():
    case = make_case()
    before = copy.deepcopy(case)

    new2, new3, diagnostics = update_skew_parameters(
        **case
    )

    for index, new in (
        (2, new2),
        (3, new3),
    ):
        np.testing.assert_allclose(
            diagnostics[f"signal{index}"],
            -0.5
            * diagnostics[f"derivative{index}"],
        )

        np.testing.assert_allclose(
            new,
            (
                case[f"theta{index}"]
                + case["tau_E"]
                * diagnostics[f"signal{index}"]
            ),
        )

    np.testing.assert_allclose(
        diagnostics["theta_increment_norm"],
        np.hypot(
            diagnostics["delta_theta2"],
            diagnostics["delta_theta3"],
        ),
    )

    for key in (
        "rho",
        "phi",
        "r",
        "z",
    ):
        np.testing.assert_array_equal(
            case[key],
            before[key],
        )

    np.testing.assert_allclose(
        update_one_theta(0.4, -1.5, 0.2),
        (0.1, -0.3),
    )


# ============================================================
# ZERO DENSITY AND VALIDATION
# ============================================================


def test_zero_density_policy():
    case = make_case()

    case["r"].fill(0.0)
    case["z"].fill(0.0)

    assert compute_action_theta_derivatives(
        case["r"],
        case["z"],
        0.7,
        -0.4,
        0.5,
        0.5,
    ) == (0.0, 0.0)

    # Common nonzero laboratory momentum has zero action at
    # theta=0, but independent angle perturbations at r=0
    # can make the action infinite.
    case["z"].fill(1.0)

    with np.testing.assert_raises(ValueError):
        compute_action_theta_derivatives(
            case["r"],
            case["z"],
            0.0,
            0.0,
            0.5,
            0.5,
        )


def test_validation():
    case = make_case()

    with np.testing.assert_raises(ValueError):
        compute_discrete_theta_derivative(
            case["rho"],
            case["phi"],
            0,
            0.5,
            0.5,
        )

    case["r"][0].flat[0] = -1.0

    with np.testing.assert_raises(ValueError):
        update_skew_parameters(**case)

    case = make_case()
    case["z"] = case["z"][..., :5]

    with np.testing.assert_raises(ValueError):
        update_skew_parameters(**case)

    with np.testing.assert_raises(ValueError):
        update_one_theta(
            0.0,
            1.0,
            0.0,
        )