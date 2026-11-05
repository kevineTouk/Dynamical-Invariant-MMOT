import copy

import numpy as np

from invariant_mmot.benchmarks import make_three_marginals
from invariant_mmot.inner_solver import solve_inner
from invariant_mmot.dual import continuity_dual_update
from invariant_mmot.skew_update import update_skew_parameters
from invariant_mmot.solver import solve_mmot
from invariant_mmot.averaging_operators import (
    time_average,
    center_momentum_to_cells,
)
from invariant_mmot.continuity import continuity_residual
from invariant_mmot.marginals import terminal_marginal_residuals


STATE_KEYS = (
    "rho",
    "momentum",
    "phi",
    "phi_previous",
    "psis",
    "psis_previous",
    "r",
    "z",
    "eta",
    "eta_previous",
    "xi",
    "xi_previous",
)


# ============================================================
# BENCHMARK INITIALIZATION
# ============================================================


def make_discrete_delta_origin(grid_size, h):
    if grid_size % 2 == 0:
        raise ValueError("grid_size must be odd.")

    rho0 = np.zeros((grid_size,) * 6)
    center = grid_size // 2
    rho0[(center,) * 6] = h**-6

    return rho0


def make_terminal_product_density(target_marginals):
    """Product coupling used only for initialization."""
    mu1, mu2, mu3 = target_marginals

    return (
        mu1[:, :, None, None, None, None]
        * mu2[None, None, :, :, None, None]
        * mu3[None, None, None, None, :, :]
    )


def make_linear_density_path(rho0, rho_terminal, Nt):
    rho = np.empty((Nt + 1,) + rho0.shape)

    for k in range(Nt + 1):
        time = k / Nt

        rho[k] = (
            (1.0 - time) * rho0
            + time * rho_terminal
        )

    rho[0] = rho0

    return rho


def make_zero_momentum(Nt, cell_shape):
    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros((Nt,) + tuple(face_shape))
        )

    return momentum


def make_zero_psis(target_marginals):
    return [
        np.zeros_like(mu, dtype=float)
        for mu in target_marginals
    ]


def make_test_problem():
    grid_size = 3
    domain_min = -1.0
    domain_max = 1.0

    h = (
        domain_max - domain_min
    ) / grid_size

    coordinates = (
        domain_min
        + (np.arange(grid_size) + 0.5) * h
    )

    cell_shape = (grid_size,) * 6

    Nt = 2
    dt = 1.0 / Nt

    targets, metadata = make_three_marginals(
        coordinates,
        h,
        rotation_mu2=30.0,
        rotation_mu3=-35.0,
        stretch_x_mu3=1.30,
        stretch_y_mu3=0.78,
        moon_sigma=0.10,
        moon_scale=0.60,
        n_curve=1200,
    )

    rho0 = make_discrete_delta_origin(
        grid_size,
        h,
    )

    terminal = make_terminal_product_density(
        targets
    )

    rho_initial = make_linear_density_path(
        rho0,
        terminal,
        Nt,
    )

    return {
        "grid_size": grid_size,
        "coordinates": coordinates,
        "cell_shape": cell_shape,
        "Nt": Nt,
        "dt": dt,
        "h": h,
        "target_marginals": targets,
        "metadata": metadata,
        "rho0": rho0,
        "rho_initial": rho_initial,
        "momentum_initial": make_zero_momentum(
            Nt,
            cell_shape,
        ),
        "phi_initial": np.zeros(
            (Nt,) + cell_shape
        ),
        "psis_initial": make_zero_psis(targets),
    }


# ============================================================
# COMPOSITION AND REFERENCE HELPERS
# ============================================================


def arguments(problem=None):
    problem = (
        make_test_problem()
        if problem is None
        else problem
    )

    keys = (
        "rho_initial",
        "momentum_initial",
        "phi_initial",
        "psis_initial",
        "target_marginals",
        "dt",
        "h",
    )

    return dict(
        **{
            key: problem[key]
            for key in keys
        },
        tau_rho=0.01,
        tau_m=0.01,
        tau_phi=0.01,
        inner_iterations=2,
        outer_iterations=2,
        invariant=True,
        theta2_initial=0.12,
        theta3_initial=-0.18,
        tau_E=0.01,
    )


def assert_states_equal(actual, expected):
    for key in STATE_KEYS:
        if isinstance(actual[key], list):
            assert len(actual[key]) == len(expected[key])

            for a, b in zip(
                actual[key],
                expected[key],
            ):
                np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_array_equal(
                actual[key],
                expected[key],
            )


def manual_inner(args, bootstrap=True):
    seed = args["phi_initial"]

    if seed is None:
        seed = np.zeros_like(
            args["rho_initial"][:-1]
        )

    theta2 = (
        args["theta2_initial"]
        if args["invariant"]
        else 0.0
    )

    theta3 = (
        args["theta3_initial"]
        if args["invariant"]
        else 0.0
    )

    if bootstrap:
        seed, _, _, _ = continuity_dual_update(
            seed,
            args["rho_initial"],
            args["momentum_initial"],
            args["dt"],
            args["h"],
            theta2,
            theta3,
            args["tau_phi"],
        )

    names = (
        "rho_initial",
        "momentum_initial",
        "psis_initial",
        "target_marginals",
        "dt",
        "h",
        "tau_rho",
        "tau_m",
        "tau_phi",
        "inner_iterations",
    )

    result, _ = solve_inner(
        **{
            key: args[key]
            for key in names
        },
        phi_initial=seed,
        phi_previous_initial=seed,
        theta2=theta2,
        theta3=theta3,
        rho_floor=args.get("rho_floor", 0.0),
    )

    return result


def pairwise_action(r, z, dt, h, theta2, theta3):
    """Independent pairwise action evaluation."""
    value = 0.0

    for k in range(r.shape[0]):
        time = (k + 0.5) * dt
        blocks = []

        for i, theta in enumerate(
            (0.0, theta2, theta3)
        ):
            x = z[k, ..., 2*i]
            y = z[k, ..., 2*i+1]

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

        positive = r[k] > 0.0

        if np.any(
            (~positive)
            & (numerator > 1e-14)
        ):
            return np.inf

        value += np.sum(
            numerator[positive] / r[k][positive]
        )

    return dt * h**6 * value


# ============================================================
# INITIALIZATION
# ============================================================


def test_benchmark_masses_and_initial_terminal_marginals():
    problem = make_test_problem()
    h = problem["h"]

    for mu in problem["target_marginals"]:
        np.testing.assert_allclose(
            h**2 * np.sum(mu),
            1.0,
            atol=1e-12,
        )

    for rho in (
        problem["rho0"],
        problem["rho_initial"][-1],
    ):
        np.testing.assert_allclose(
            h**6 * np.sum(rho),
            1.0,
            atol=1e-12,
        )

    residuals = terminal_marginal_residuals(
        problem["rho_initial"][-1],
        problem["target_marginals"],
        h,
    )

    for residual in residuals:
        np.testing.assert_allclose(
            residual,
            0.0,
            atol=1e-12,
        )


def test_bootstrap_one_outer_step_matches_manual_composition():
    args = arguments()
    args["outer_iterations"] = 1

    inner = manual_inner(args)

    theta2, theta3, skew = update_skew_parameters(
        inner["rho"],
        inner["phi"],
        args["theta2_initial"],
        args["theta3_initial"],
        args["dt"],
        args["h"],
        args["tau_E"],
        r=inner["r"],
        z=inner["z"],
    )

    result, history = solve_mmot(**args)

    assert_states_equal(result, inner)

    np.testing.assert_allclose(
        (result["theta2"], result["theta3"]),
        (theta2, theta3),
    )

    assert result["bootstrap_phi"] is True
    assert result["bootstrap_h1_solves"] == 1
    assert result["bootstrap_cg"]["converged"]
    assert result["bootstrap_increment_norm"] > 0.0

    for i in (2, 3):
        np.testing.assert_allclose(
            history[f"delta_theta{i}"][0],
            skew[f"delta_theta{i}"],
        )

        assert (
            history[f"theta{i}_before"][0]
            == args[f"theta{i}_initial"]
        )


def test_none_phi_seed_equals_explicit_zero_seed():
    args = arguments()
    args["outer_iterations"] = 1

    explicit, _ = solve_mmot(**args)

    args["phi_initial"] = None
    implicit, _ = solve_mmot(**args)

    assert_states_equal(explicit, implicit)

    assert explicit["theta2"] == implicit["theta2"]
    assert explicit["theta3"] == implicit["theta3"]


def test_bootstrap_disabled_matches_unbootstrapped_inner():
    args = arguments()

    args.update(
        outer_iterations=1,
        bootstrap_phi=False,
    )

    inner = manual_inner(
        args,
        bootstrap=False,
    )

    result, _ = solve_mmot(**args)

    assert_states_equal(result, inner)

    assert result["bootstrap_h1_solves"] == 0
    assert result["bootstrap_time"] == 0.0
    assert result["bootstrap_increment_norm"] == 0.0


# ============================================================
# CLASSICAL MODE, BUDGETS, AND HISTORIES
# ============================================================


def test_classical_keeps_angles_zero_and_preserves_full_inner_state():
    args = arguments()

    args.update(
        invariant=False,
        theta2_initial=1.23,
        theta3_initial=-0.87,
        outer_iterations=3,
    )

    result, history = solve_mmot(**args)

    manual_args = dict(
        args,
        inner_iterations=(
            args["inner_iterations"]
            * args["outer_iterations"]
        ),
    )

    inner = manual_inner(manual_args)

    assert_states_equal(result, inner)

    for key in (
        "theta2",
        "theta3",
        "angle2_degrees",
        "angle3_degrees",
        "delta_theta2",
        "delta_theta3",
        "theta_increment_norm",
        "skew_signal2",
        "skew_signal3",
    ):
        np.testing.assert_array_equal(
            history[key],
            np.zeros(3),
        )

        assert result[key] == 0.0


def test_exact_budget_and_scalar_history():
    args = arguments()

    args.update(
        inner_iterations=3,
        outer_iterations=3,
    )

    result, history = solve_mmot(**args)

    assert result["total_inner_iterations"] == 9
    assert result["inner_iterations"] == 3
    assert result["outer_iterations"] == 3
    assert result["bootstrap_h1_solves"] == 1
    assert history["outer_iteration"] == [1, 2, 3]

    for values in history.values():
        assert len(values) == 3
        assert all(
            np.isscalar(value)
            for value in values
        )

    for key in (
        "state_increment_norm",
        "outer_increment_norm",
        "inner_increment_norm",
        "continuity_norm",
        "marginal_norm",
        "density_link_norm",
        "momentum_link_norm",
        "feasibility_norm",
    ):
        assert np.all(
            np.isfinite(history[key])
        )

        assert np.all(
            np.asarray(history[key]) >= 0.0
        )

    for key in STATE_KEYS:
        assert key in result


def test_angle_propagation_and_degrees():
    args = arguments()
    args["outer_iterations"] = 3

    result, history = solve_mmot(**args)

    for i in (2, 3):
        np.testing.assert_array_equal(
            history[f"theta{i}"][:-1],
            history[f"theta{i}_before"][1:],
        )

        np.testing.assert_allclose(
            history[f"angle{i}_degrees"],
            np.rad2deg(history[f"theta{i}"]),
        )

        np.testing.assert_allclose(
            result[f"angle{i}_degrees"],
            np.rad2deg(result[f"theta{i}"]),
        )


# ============================================================
# INITIAL DELTA AND INPUT PROTECTION
# ============================================================


def test_initial_delta_preserved_and_inputs_not_mutated():
    args = arguments()
    before = copy.deepcopy(args)

    result, _ = solve_mmot(**args)

    np.testing.assert_array_equal(
        result["rho"][0],
        args["rho_initial"][0],
    )

    assert np.count_nonzero(result["rho"][0]) == 1

    np.testing.assert_allclose(
        np.sum(result["rho"][0]) * args["h"]**6,
        1.0,
    )

    for key, value in before.items():
        if isinstance(value, list):
            for old, new in zip(value, args[key]):
                np.testing.assert_array_equal(old, new)

        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(
                value,
                args[key],
            )


# ============================================================
# DIAGNOSTIC ANGLE CONSISTENCY
# ============================================================


def test_post_update_action_and_feasibility_match_returned_angles():
    args = arguments()
    args["outer_iterations"] = 1

    result, history = solve_mmot(**args)

    dt = args["dt"]
    h = args["h"]

    theta2 = result["theta2"]
    theta3 = result["theta3"]

    midpoint = time_average(result["rho"])

    centered = center_momentum_to_cells(
        result["momentum"],
        result["rho"].shape[1:],
    )

    expected_action = pairwise_action(
        midpoint,
        centered,
        dt,
        h,
        theta2,
        theta3,
    )

    np.testing.assert_allclose(
        result["barycentric_action"],
        expected_action,
        rtol=1e-12,
    )

    assert (
        result["kinetic_action"]
        == result["barycentric_action"]
    )

    expected_auxiliary = pairwise_action(
        result["r"],
        result["z"],
        dt,
        h,
        theta2,
        theta3,
    )

    np.testing.assert_allclose(
        result["auxiliary_action"],
        expected_auxiliary,
        rtol=1e-12,
    )

    continuity = continuity_residual(
        result["rho"],
        result["momentum"],
        dt,
        h,
        theta2,
        theta3,
    )

    marginals = terminal_marginal_residuals(
        result["rho"][-1],
        args["target_marginals"],
        h,
    )

    density_link = result["r"] - midpoint
    momentum_link = result["z"] - centered

    squared = (
        dt
        * h**6
        * (
            np.sum(continuity**2)
            + np.sum(density_link**2)
            + np.sum(momentum_link**2)
        )
        + h**2
        * sum(
            np.sum(residual**2)
            for residual in marginals
        )
    )

    np.testing.assert_allclose(
        result["feasibility_norm"],
        np.sqrt(squared),
    )

    assert (
        result["barycentric_action"]
        == history["barycentric_action"][-1]
    )

    inner = manual_inner(args)

    np.testing.assert_allclose(
        history["inner_barycentric_action"][0],
        inner["barycentric_action"],
    )


# ============================================================
# EXACT OUTER CONTINUATION
# ============================================================


def test_exact_outer_warm_continuation_without_second_bootstrap():
    args = arguments()
    args["outer_iterations"] = 3

    full, full_history = solve_mmot(**args)

    first, first_history = solve_mmot(
        **dict(args, outer_iterations=1)
    )

    resumed = dict(
        args,
        outer_iterations=2,
        bootstrap_phi=False,
        theta2_initial=first["theta2"],
        theta3_initial=first["theta3"],
    )

    for key in STATE_KEYS:
        resumed[key + "_initial"] = first[key]

    second, second_history = solve_mmot(
        **resumed
    )

    assert_states_equal(full, second)

    assert full["theta2"] == second["theta2"]
    assert full["theta3"] == second["theta3"]

    for key in full_history:
        if key not in (
            "outer_iteration",
            "inner_time",
            "skew_time",
            "outer_time",
        ):
            np.testing.assert_array_equal(
                full_history[key],
                first_history[key] + second_history[key],
            )

    assert second["bootstrap_h1_solves"] == 0


# ============================================================
# VALIDATION
# ============================================================


def test_validation():
    for count in (0, -1, 1.5):
        args = arguments()
        args["outer_iterations"] = count

        with np.testing.assert_raises(ValueError):
            solve_mmot(**args)

    args = arguments()
    args["tau_E"] = None

    with np.testing.assert_raises(ValueError):
        solve_mmot(**args)

    args = arguments()

    args["phi_previous_initial"] = (
        args["phi_initial"].copy()
    )

    with np.testing.assert_raises(ValueError):
        solve_mmot(**args)


# ============================================================
# AUXILIARY DENSITY FLOOR
# ============================================================


def test_positive_floor_classical_matches_single_inner_budget():
    args = arguments()

    args.update(
        invariant=False,
        rho_floor=0.05,
        outer_iterations=3,
    )

    before = copy.deepcopy(args)

    result, history = solve_mmot(**args)

    manual_args = dict(
        args,
        inner_iterations=6,
    )

    inner = manual_inner(manual_args)

    assert_states_equal(result, inner)

    assert np.all(
        result["r"] >= args["rho_floor"]
    )

    assert result["rho_floor"] == args["rho_floor"]
    assert result["total_inner_iterations"] == 6
    assert history["outer_iteration"] == [1, 2, 3]

    assert np.all(
        np.isfinite(history["auxiliary_action"])
    )

    np.testing.assert_array_equal(
        result["rho"][0],
        before["rho_initial"][0],
    )

    for target, original in zip(
        args["target_marginals"],
        before["target_marginals"],
    ):
        np.testing.assert_array_equal(
            target,
            original,
        )


def test_positive_floor_outer_warm_continuation():
    for invariant in (False, True):
        args = arguments()

        args.update(
            invariant=invariant,
            rho_floor=0.05,
            outer_iterations=3,
        )

        full, h_full = solve_mmot(**args)

        first, h_first = solve_mmot(
            **dict(args, outer_iterations=1)
        )

        resumed = dict(
            args,
            outer_iterations=2,
            bootstrap_phi=False,
            theta2_initial=first["theta2"],
            theta3_initial=first["theta3"],
        )

        for key in STATE_KEYS:
            resumed[key + "_initial"] = first[key]

        before = copy.deepcopy(resumed)

        last, h_last = solve_mmot(**resumed)

        assert_states_equal(full, last)

        for key in h_full:
            if key not in (
                "outer_iteration",
                "inner_time",
                "skew_time",
                "outer_time",
            ):
                np.testing.assert_array_equal(
                    h_full[key],
                    h_first[key] + h_last[key],
                )

        assert last["rho_floor"] == 0.05
        assert last["bootstrap_h1_solves"] == 0

        for key in STATE_KEYS:
            name = key + "_initial"

            if isinstance(before[name], list):
                for a, b in zip(
                    before[name],
                    resumed[name],
                ):
                    np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_array_equal(
                    before[name],
                    resumed[name],
                )


def test_explicit_zero_floor_matches_default():
    args = arguments()
    args["invariant"] = False

    default, h_default = solve_mmot(**args)

    explicit, h_explicit = solve_mmot(
        **args,
        rho_floor=0.0,
    )

    assert_states_equal(default, explicit)

    for key in h_default:
        if key not in (
            "inner_time",
            "skew_time",
            "outer_time",
        ):
            np.testing.assert_array_equal(
                h_default[key],
                h_explicit[key],
            )

    assert explicit["rho_floor"] == 0.0


def test_floor_validation_and_warm_density_rejection():
    for floor in (
        -0.1,
        np.nan,
        np.inf,
        [0.1, 0.2],
    ):
        with np.testing.assert_raises(ValueError):
            solve_mmot(
                **arguments(),
                rho_floor=floor,
            )

    args = arguments()

    args.update(
        invariant=False,
        rho_floor=0.05,
        bootstrap_phi=False,
    )

    args["r_initial"] = np.full_like(
        args["phi_initial"],
        0.04,
    )

    before = args["r_initial"].copy()

    with np.testing.assert_raises(ValueError):
        solve_mmot(**args)

    np.testing.assert_array_equal(
        args["r_initial"],
        before,
    )


def test_positive_floor_invariant_matches_manual_outer_composition():
    args = arguments()

    args.update(
        rho_floor=0.05,
        outer_iterations=3,
        inner_iterations=4,
        tau_rho=0.4,
        tau_m=0.4,
        tau_phi=0.4,
        tau_E=0.001,
        theta2_initial=0.0,
        theta3_initial=0.0,
    )

    before = copy.deepcopy(args)

    result, history = solve_mmot(**args)

    theta2 = args["theta2_initial"]
    theta3 = args["theta3_initial"]

    inner = manual_inner(args)

    for k in range(args["outer_iterations"]):
        if k:
            initial = {
                key + "_initial": inner[key]
                for key in STATE_KEYS
            }

            inner, _ = solve_inner(
                **initial,
                target_marginals=args["target_marginals"],
                dt=args["dt"],
                h=args["h"],
                theta2=theta2,
                theta3=theta3,
                tau_rho=args["tau_rho"],
                tau_m=args["tau_m"],
                tau_phi=args["tau_phi"],
                inner_iterations=args["inner_iterations"],
                rho_floor=args["rho_floor"],
            )

        assert np.all(
            inner["r"] >= args["rho_floor"]
        )

        theta2, theta3, skew = update_skew_parameters(
            inner["rho"],
            inner["phi"],
            theta2,
            theta3,
            args["dt"],
            args["h"],
            args["tau_E"],
            r=inner["r"],
            z=inner["z"],
        )

        assert history["theta2"][k] == theta2
        assert history["theta3"][k] == theta3

        for i in (2, 3):
            assert (
                history[f"action_derivative{i}"][k]
                == skew[f"action_derivative{i}"]
            )

            assert (
                history[f"continuity_derivative{i}"][k]
                == skew[f"continuity_derivative{i}"]
            )

        expected = pairwise_action(
            inner["r"],
            inner["z"],
            args["dt"],
            args["h"],
            theta2,
            theta3,
        )

        np.testing.assert_allclose(
            history["auxiliary_action"][k],
            expected,
            rtol=1e-12,
        )

    assert_states_equal(result, inner)

    assert result["total_inner_iterations"] == 12
    assert result["bootstrap_h1_solves"] == 1
    assert result["rho_floor"] == args["rho_floor"]

    assert np.all(
        np.isfinite(history["auxiliary_action"])
    )

    for target, original in zip(
        args["target_marginals"],
        before["target_marginals"],
    ):
        np.testing.assert_array_equal(
            target,
            original,
        )

    np.testing.assert_array_equal(
        result["rho"][0],
        before["rho_initial"][0],
    )