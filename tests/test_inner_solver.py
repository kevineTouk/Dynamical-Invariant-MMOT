import copy

import numpy as np

from invariant_mmot.inner_solver import (
    inner_iteration,
    solve_inner,
    continuity_residual_norm,
    marginal_residual_norm,
    combined_feasibility_norm,
)
from invariant_mmot.primal import primal_update
from invariant_mmot.dual import dual_update
from invariant_mmot.averaging_operators import (
    time_average,
    center_momentum_to_cells,
)
from invariant_mmot.marginals import (
    marginalize_terminal_density,
)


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
# HELPERS
# ============================================================


def make_case(fixed_point=False):
    """
    Small normalized test problem.

    The default uses rho[0]=delta_0.
    fixed_point=True is a synthetic constant-density test.
    """
    nt = 2
    shape = (3,) * 6
    h = 0.5

    rho = np.full(
        (nt + 1,) + shape,
        1.0 / (3.0 * h)**6,
    )

    if not fixed_point:
        rho[0] = 0.0
        rho[(0,) + (1,) * 6] = h**-6

    momentum = []

    for axis in range(6):
        face_shape = list(shape)
        face_shape[axis] -= 1

        momentum.append(
            np.zeros(
                (nt,) + tuple(face_shape)
            )
        )

    return dict(
        rho_initial=rho,
        momentum_initial=momentum,
        phi_initial=np.zeros(
            (nt,) + shape
        ),
        psis_initial=[
            np.zeros((3, 3))
            for _ in range(3)
        ],
        target_marginals=[
            marginalize_terminal_density(
                rho[-1], i, h
            )
            for i in range(3)
        ],
        dt=0.5,
        h=h,
        theta2=0.0 if fixed_point else 0.7,
        theta3=0.0 if fixed_point else -0.4,
        tau_rho=0.001,
        tau_m=0.001,
        tau_phi=0.001,
    )


def initial_state(case):
    rho, momentum, phi, psis = [
        case[name + "_initial"]
        for name in (
            "rho",
            "momentum",
            "phi",
            "psis",
        )
    ]

    state = dict(
        rho=rho,
        momentum=momentum,
        phi=phi,
        psis=psis,
        r=time_average(rho),
        z=center_momentum_to_cells(
            momentum,
            rho.shape[1:],
        ),
        eta=np.zeros_like(phi),
        xi=np.zeros(
            phi.shape + (6,)
        ),
    )

    for name in ("phi", "psis", "eta", "xi"):
        state[name + "_previous"] = copy.deepcopy(
            state[name]
        )

    return state


def iteration_options(case):
    names = (
        "target_marginals",
        "dt",
        "h",
        "theta2",
        "theta3",
        "tau_rho",
        "tau_m",
        "tau_phi",
    )

    return {
        name: case[name]
        for name in names
    }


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


def resume_arguments(case, result):
    resumed = dict(case)

    for key in STATE_KEYS:
        resumed[key + "_initial"] = result[key]

    return resumed


def reference_action(r, z, dt, h, theta2, theta3):
    """Independent pairwise action calculation for positive r."""
    assert np.all(r > 0.0)

    total = 0.0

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

        total += np.sum(
            numerator / r[k]
        )

    return dt * h**6 * total


# ============================================================
# FEASIBILITY NORMS
# ============================================================


def test_weighted_residual_norms():
    dt = 0.5
    h = 0.5

    continuity = np.ones(
        (2,) + (3,) * 6
    )

    marginals = [
        np.full((3, 3), value)
        for value in (1.0, 2.0, 0.5)
    ]

    np.testing.assert_allclose(
        continuity_residual_norm(
            continuity, dt, h
        ),
        np.sqrt(
            dt * h**6 * continuity.size
        ),
    )

    np.testing.assert_allclose(
        marginal_residual_norm(marginals, h),
        np.sqrt(
            h**2 * 9 * (1.0 + 4.0 + 0.25)
        ),
    )

    assert continuity_residual_norm(
        np.zeros_like(continuity), dt, h
    ) == 0.0

    assert marginal_residual_norm(
        [np.zeros((3, 3))] * 3, h
    ) == 0.0


def test_combined_feasibility_includes_auxiliary_constraints():
    continuity = np.ones(
        (2,) + (3,) * 6
    )
    marginals = [np.ones((3, 3))] * 3

    density_link = 2.0 * continuity
    momentum_link = (
        np.ones(continuity.shape + (6,)) * 3.0
    )

    dt = 0.5
    h = 0.5

    base_squared = (
        dt * h**6 * np.sum(continuity**2)
        + h**2
        * sum(
            np.sum(value**2)
            for value in marginals
        )
    )

    np.testing.assert_allclose(
        combined_feasibility_norm(
            continuity, marginals, dt, h
        ),
        np.sqrt(base_squared),
    )

    expected_squared = (
        base_squared
        + dt * h**6 * (
            np.sum(density_link**2)
            + np.sum(momentum_link**2)
        )
    )

    np.testing.assert_allclose(
        combined_feasibility_norm(
            continuity,
            marginals,
            dt,
            h,
            density_link,
            momentum_link,
        ),
        np.sqrt(expected_squared),
    )


# ============================================================
# FIXED BUDGET AND COMPONENT INTEGRATION
# ============================================================


def test_fixed_point_executes_full_budget():
    case = make_case(fixed_point=True)

    result, history = solve_inner(
        **case,
        inner_iterations=7,
    )

    assert result["iterations"] == 7
    assert history["iteration"] == list(range(1, 8))

    assert_states_equal(
        result,
        initial_state(case),
    )

    for key in (
        "increment_norm",
        "barycentric_action",
        "auxiliary_action",
        "feasibility_norm",
    ):
        np.testing.assert_array_equal(
            history[key],
            np.zeros(7),
        )


def test_cold_start_matches_direct_iteration():
    case = make_case()
    rng = np.random.default_rng(201)

    case["phi_initial"][:] = (
        0.01
        * rng.normal(
            size=case["phi_initial"].shape
        )
    )

    state = initial_state(case)

    direct, diagnostics = inner_iteration(
        **state,
        **iteration_options(case),
    )

    result, history = solve_inner(
        **case,
        inner_iterations=1,
    )

    assert_states_equal(result, direct)

    np.testing.assert_allclose(
        history["increment_norm"][0],
        diagnostics["increment_norm"],
    )


def test_iteration_matches_separate_primal_and_dual_steps():
    case = make_case()
    state = initial_state(case)
    rng = np.random.default_rng(202)

    for name in (
        "phi",
        "phi_previous",
        "eta",
        "eta_previous",
        "xi",
        "xi_previous",
    ):
        state[name][:] = (
            0.01 * rng.normal(size=state[name].shape)
        )

    new, diagnostics = inner_iteration(
        **state,
        **iteration_options(case),
    )

    (
        rho,
        momentum,
        r,
        z,
        phi_bar,
        psis_bar,
    ) = primal_update(
        state["rho"],
        state["momentum"],
        state["phi"],
        state["phi_previous"],
        state["psis"],
        state["psis_previous"],
        case["dt"],
        case["h"],
        case["theta2"],
        case["theta3"],
        case["tau_rho"],
        case["tau_m"],
        r_old=state["r"],
        z_old=state["z"],
        eta=state["eta"],
        eta_previous=state["eta_previous"],
        xi=state["xi"],
        xi_previous=state["xi_previous"],
    )

    (
        phi,
        psis,
        eta,
        xi,
        dual_diagnostics,
    ) = dual_update(
        state["phi"],
        state["psis"],
        rho,
        momentum,
        case["target_marginals"],
        case["dt"],
        case["h"],
        case["theta2"],
        case["theta3"],
        case["tau_phi"],
        eta=state["eta"],
        xi=state["xi"],
        r=r,
        z=z,
    )

    expected = dict(
        rho=rho,
        momentum=momentum,
        r=r,
        z=z,
        phi=phi,
        psis=psis,
        eta=eta,
        xi=xi,
    )

    for name in ("phi", "psis", "eta", "xi"):
        expected[name + "_previous"] = state[name]

    assert_states_equal(new, expected)

    np.testing.assert_array_equal(
        diagnostics["phi_bar"],
        phi_bar,
    )

    for actual, expected_psi in zip(
        diagnostics["psis_bar"],
        psis_bar,
    ):
        np.testing.assert_array_equal(
            actual, expected_psi
        )

    for key in (
        "continuity_residual",
        "density_link_residual",
        "momentum_link_residual",
    ):
        np.testing.assert_array_equal(
            diagnostics[key],
            dual_diagnostics[key],
        )


# ============================================================
# WARM STARTS
# ============================================================


def test_exact_warm_start_continuation():
    case = make_case()

    full, full_history = solve_inner(
        **case,
        inner_iterations=5,
    )

    first, first_history = solve_inner(
        **case,
        inner_iterations=2,
    )

    second, second_history = solve_inner(
        **resume_arguments(case, first),
        inner_iterations=3,
    )

    assert_states_equal(full, second)

    for key in full_history:
        if key != "iteration":
            np.testing.assert_array_equal(
                full_history[key],
                first_history[key] + second_history[key],
            )


def test_auxiliary_warm_start_values_are_used():
    case = make_case(fixed_point=True)
    state = initial_state(case)
    rng = np.random.default_rng(203)

    state["r"] += 0.1

    state["z"][:] = (
        0.01 * rng.normal(size=state["z"].shape)
    )

    for name in (
        "phi",
        "phi_previous",
        "eta",
        "eta_previous",
        "xi",
        "xi_previous",
    ):
        state[name][:] = (
            0.01 * rng.normal(size=state[name].shape)
        )

    direct, _ = inner_iteration(
        **state,
        **iteration_options(case),
    )

    result, _ = solve_inner(
        **resume_arguments(case, state),
        inner_iterations=1,
    )

    assert_states_equal(result, direct)

    cold, _ = solve_inner(
        **case,
        inner_iterations=1,
    )

    assert not np.allclose(
        result["z"],
        cold["z"],
    )


# ============================================================
# HISTORY AND INITIAL CONDITION
# ============================================================


def test_history_is_scalar_only_and_has_exact_lengths():
    case = make_case()

    result, history = solve_inner(
        **case,
        inner_iterations=4,
    )

    for values in history.values():
        assert len(values) == 4
        assert all(
            np.isscalar(value)
            for value in values
        )

    for key in (
        "increment_norm",
        "continuity_norm",
        "marginal_norm",
        "density_link_norm",
        "momentum_link_norm",
        "feasibility_norm",
    ):
        assert np.all(np.isfinite(history[key]))
        assert np.all(np.asarray(history[key]) >= 0.0)
        assert result[key] == history[key][-1]

    for name in STATE_KEYS:
        assert name in result

    for name in (
        "rho",
        "r",
        "z",
        "phi",
        "eta",
        "xi",
    ):
        assert np.all(np.isfinite(result[name]))

    assert np.all(result["rho"] >= 0.0)
    assert np.all(result["r"] >= 0.0)


def test_initial_delta_is_preserved_exactly():
    case = make_case()
    prescribed = case["rho_initial"][0].copy()

    result, _ = solve_inner(
        **case,
        inner_iterations=4,
    )

    np.testing.assert_array_equal(
        result["rho"][0],
        prescribed,
    )

    assert np.count_nonzero(result["rho"][0]) == 1

    np.testing.assert_allclose(
        np.sum(result["rho"][0]) * case["h"]**6,
        1.0,
    )


# ============================================================
# ACTION AND INCREMENT DIAGNOSTICS
# ============================================================


def test_barycentric_action_diagnostics_match_pairwise_reference():
    case = make_case(fixed_point=True)
    case["theta2"] = 0.8
    case["theta3"] = -0.6

    state = initial_state(case)
    rng = np.random.default_rng(204)

    for component in state["momentum"]:
        component[:] = (
            0.02 * rng.normal(size=component.shape)
        )

    state["z"] = center_momentum_to_cells(
        state["momentum"],
        state["rho"].shape[1:],
    )

    new, diagnostics = inner_iteration(
        **state,
        **iteration_options(case),
    )

    physical_action = reference_action(
        time_average(new["rho"]),
        center_momentum_to_cells(
            new["momentum"],
            new["rho"].shape[1:],
        ),
        case["dt"],
        case["h"],
        case["theta2"],
        case["theta3"],
    )

    auxiliary_action = reference_action(
        new["r"],
        new["z"],
        case["dt"],
        case["h"],
        case["theta2"],
        case["theta3"],
    )

    assert physical_action > 0.0
    assert auxiliary_action > 0.0

    np.testing.assert_allclose(
        diagnostics["barycentric_action"],
        physical_action,
        rtol=1e-12,
    )

    np.testing.assert_allclose(
        diagnostics["auxiliary_action"],
        auxiliary_action,
        rtol=1e-12,
    )

    assert (
        diagnostics["kinetic_action"]
        == diagnostics["barycentric_action"]
    )


def test_increment_norm_includes_auxiliary_variables():
    case = make_case(fixed_point=True)
    state = initial_state(case)
    state["r"] += 0.1

    new, diagnostics = inner_iteration(
        **state,
        **iteration_options(case),
    )

    for name in (
        "rho",
        "phi",
        "r",
        "z",
        "xi",
    ):
        np.testing.assert_array_equal(
            new[name],
            state[name],
        )

    expected = np.sqrt(
        case["dt"]
        * case["h"]**6
        * np.sum(
            (new["eta"] - state["eta"])**2
        )
    )

    assert expected > 0.0

    np.testing.assert_allclose(
        diagnostics["increment_norm"],
        expected,
        rtol=1e-12,
    )


# ============================================================
# INPUT PROTECTION AND VALIDATION
# ============================================================


def test_solver_does_not_mutate_inputs():
    case = make_case()
    before = copy.deepcopy(case)

    solve_inner(
        **case,
        inner_iterations=3,
    )

    for key, value in before.items():
        if isinstance(value, list):
            for old, new in zip(value, case[key]):
                np.testing.assert_array_equal(old, new)

        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(
                value, case[key]
            )


def test_solver_validation():
    for count in (0, -1, 1.5):
        with np.testing.assert_raises(ValueError):
            solve_inner(
                **make_case(),
                inner_iterations=count,
            )

    case = make_case()
    case["dt"] = 0.25

    with np.testing.assert_raises(ValueError):
        solve_inner(
            **case,
            inner_iterations=1,
        )

    for name in (
        "r_initial",
        "eta_initial",
        "eta_previous_initial",
    ):
        case = make_case()
        case[name] = np.zeros(
            (1,) + (3,) * 6
        )

        with np.testing.assert_raises(ValueError):
            solve_inner(
                **case,
                inner_iterations=1,
            )

    for name in (
        "z_initial",
        "xi_initial",
        "xi_previous_initial",
    ):
        case = make_case()
        case[name] = np.zeros(
            (2,) + (3,) * 6 + (5,)
        )

        with np.testing.assert_raises(ValueError):
            solve_inner(
                **case,
                inner_iterations=1,
            )


# ============================================================
# AUXILIARY DENSITY FLOOR
# ============================================================


def test_explicit_zero_floor_matches_default():
    case = make_case()

    default, h_default = solve_inner(
        **case,
        inner_iterations=3,
    )

    explicit, h_explicit = solve_inner(
        **case,
        inner_iterations=3,
        rho_floor=0.0,
    )

    assert_states_equal(default, explicit)
    assert h_default == h_explicit
    assert explicit["rho_floor"] == 0.0


def test_positive_floor_cold_start_and_direct_composition():
    case = make_case()
    floor = 0.2

    state = initial_state(case)
    state["r"] = np.maximum(
        state["r"], floor
    )

    direct, diagnostics = inner_iteration(
        **state,
        **iteration_options(case),
        rho_floor=floor,
    )

    result, history = solve_inner(
        **case,
        inner_iterations=1,
        rho_floor=floor,
    )

    assert_states_equal(result, direct)
    assert np.all(result["r"] >= floor)
    assert result["rho_floor"] == floor

    assert (
        history["auxiliary_action"][0]
        == diagnostics["auxiliary_action"]
    )


def test_positive_floor_enforced_in_every_iteration_and_action():
    case = make_case()
    floor = 0.05

    state = initial_state(case)
    state["r"][:] = floor
    state["eta"][:] = 100.0
    state["eta_previous"][:] = 100.0

    rng = np.random.default_rng(211)

    state["z"][:] = (
        0.02 * rng.normal(size=state["z"].shape)
    )

    before = copy.deepcopy(state)
    case = resume_arguments(case, state)

    result, history = solve_inner(
        **case,
        inner_iterations=4,
        rho_floor=floor,
    )

    manual = state
    expected_actions = []

    for _ in range(4):
        manual, diagnostics = inner_iteration(
            **manual,
            **iteration_options(case),
            rho_floor=floor,
        )

        assert np.all(manual["r"] >= floor)
        assert np.any(manual["r"] == floor)

        action = reference_action(
            manual["r"],
            manual["z"],
            case["dt"],
            case["h"],
            case["theta2"],
            case["theta3"],
        )

        np.testing.assert_allclose(
            diagnostics["auxiliary_action"],
            action,
            rtol=1e-12,
        )

        expected_actions.append(action)

    assert_states_equal(result, manual)
    assert_states_equal(state, before)

    np.testing.assert_allclose(
        history["auxiliary_action"],
        expected_actions,
        rtol=1e-12,
    )

    assert np.all(
        np.isfinite(history["auxiliary_action"])
    )

    assert result["iterations"] == 4
    assert history["iteration"] == [1, 2, 3, 4]

    np.testing.assert_array_equal(
        result["rho"][0],
        before["rho"][0],
    )


def test_positive_floor_exact_warm_continuation():
    case = make_case()
    floor = 0.2

    full, h_full = solve_inner(
        **case,
        inner_iterations=5,
        rho_floor=floor,
    )

    first, h_first = solve_inner(
        **case,
        inner_iterations=2,
        rho_floor=floor,
    )

    resumed = resume_arguments(case, first)
    snapshot = copy.deepcopy(resumed)

    last, h_last = solve_inner(
        **resumed,
        inner_iterations=3,
        rho_floor=floor,
    )

    assert_states_equal(full, last)

    assert_states_equal(
        first,
        {
            key: resumed[key + "_initial"]
            for key in STATE_KEYS
        },
    )

    for key in h_full:
        if key != "iteration":
            np.testing.assert_array_equal(
                h_full[key],
                h_first[key] + h_last[key],
            )

    np.testing.assert_array_equal(
        resumed["r_initial"],
        snapshot["r_initial"],
    )

    assert last["rho_floor"] == floor


def test_positive_floor_fixed_point_still_executes_full_budget():
    case = make_case(fixed_point=True)

    result, history = solve_inner(
        **case,
        inner_iterations=7,
        rho_floor=0.01,
    )

    assert_states_equal(
        result,
        initial_state(case),
    )

    assert result["iterations"] == 7
    assert history["iteration"] == list(range(1, 8))

    np.testing.assert_array_equal(
        history["increment_norm"],
        np.zeros(7),
    )


def test_floor_validation_and_explicit_warm_density():
    for floor in (
        -0.1,
        np.nan,
        np.inf,
        [0.1, 0.2],
    ):
        with np.testing.assert_raises(ValueError):
            solve_inner(
                **make_case(),
                inner_iterations=1,
                rho_floor=floor,
            )

        case = make_case()

        with np.testing.assert_raises(ValueError):
            inner_iteration(
                **initial_state(case),
                **iteration_options(case),
                rho_floor=floor,
            )

    case = make_case()

    case["r_initial"] = np.full_like(
        case["phi_initial"],
        0.04,
    )

    before = case["r_initial"].copy()

    with np.testing.assert_raises(ValueError):
        solve_inner(
            **case,
            inner_iterations=1,
            rho_floor=0.05,
        )

    np.testing.assert_array_equal(
        case["r_initial"],
        before,
    )