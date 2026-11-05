import numpy as np
import pytest

from invariant_mmot.geometry import (
    rotation_matrix,
)

from invariant_mmot.barycentric_action import (
    barycentric_lagrangian_equal_weights,
    barycentric_lagrangian_pairwise_equal_weights,
    rotate_momenta_to_moving_frame,
    moving_frame_relative_momenta,
    barycentric_momentum_numerator,
    barycentric_action_density,
    barycentric_action,
)


# ============================================================
# BARYCENTRIC LAGRANGIAN
# ============================================================


def test_barycentric_lagrangian_identical_velocities_is_zero():
    v = np.array(
        [
            1.2,
            -0.7,
        ]
    )

    value = (
        barycentric_lagrangian_equal_weights(
            v,
            v,
            v,
        )
    )

    assert np.allclose(
        value,
        0.0,
    )


def test_barycentric_lagrangian_is_nonnegative():
    rng = np.random.default_rng(
        20261026
    )

    v1 = rng.standard_normal(
        (
            20,
            2,
        )
    )

    v2 = rng.standard_normal(
        (
            20,
            2,
        )
    )

    v3 = rng.standard_normal(
        (
            20,
            2,
        )
    )

    value = (
        barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    assert np.all(
        value >= -1e-14
    )


def test_mean_form_matches_pairwise_form():
    rng = np.random.default_rng(
        12345
    )

    v1 = rng.standard_normal(
        (
            13,
            2,
        )
    )

    v2 = rng.standard_normal(
        (
            13,
            2,
        )
    )

    v3 = rng.standard_normal(
        (
            13,
            2,
        )
    )

    mean_form = (
        barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    pairwise_form = (
        barycentric_lagrangian_pairwise_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    assert np.allclose(
        mean_form,
        pairwise_form,
        atol=1e-12,
    )


def test_known_barycentric_value():
    v1 = np.array(
        [
            1.0,
            0.0,
        ]
    )

    v2 = np.array(
        [
            0.0,
            1.0,
        ]
    )

    v3 = np.array(
        [
            0.0,
            0.0,
        ]
    )

    expected = (
        (
            np.sum(
                (v1 - v2)**2
            )
            +
            np.sum(
                (v1 - v3)**2
            )
            +
            np.sum(
                (v2 - v3)**2
            )
        )
        / 9.0
    )

    result = (
        barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    assert np.allclose(
        result,
        expected,
    )


# ============================================================
# ROTATIONAL STRUCTURE
# ============================================================


def test_common_rotation_invariance():
    """
    The barycentric Lagrangian is invariant under one common
    orthogonal rotation of all three velocities.
    """

    rng = np.random.default_rng(
        47
    )

    v1 = rng.standard_normal(
        (
            8,
            2,
        )
    )

    v2 = rng.standard_normal(
        (
            8,
            2,
        )
    )

    v3 = rng.standard_normal(
        (
            8,
            2,
        )
    )

    angle = 0.83

    R = rotation_matrix(
        angle
    )

    Rv1 = np.einsum(
        "...j,ij->...i",
        v1,
        R,
    )

    Rv2 = np.einsum(
        "...j,ij->...i",
        v2,
        R,
    )

    Rv3 = np.einsum(
        "...j,ij->...i",
        v3,
        R,
    )

    original = (
        barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    rotated = (
        barycentric_lagrangian_equal_weights(
            Rv1,
            Rv2,
            Rv3,
        )
    )

    assert np.allclose(
        rotated,
        original,
        atol=1e-12,
    )


def test_independent_rotation_changes_lagrangian():
    """
    Independent rotations generally change the barycentric
    Lagrangian.

    This is exactly why Q_t^{-1} must remain inside the
    invariant MMOT action.
    """

    v1 = np.array(
        [
            1.0,
            0.0,
        ]
    )

    v2 = np.array(
        [
            1.0,
            0.0,
        ]
    )

    v3 = np.array(
        [
            1.0,
            0.0,
        ]
    )

    original = (
        barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    R = rotation_matrix(
        np.pi / 2.0
    )

    rotated_v2 = (
        R
        @ v2
    )

    independently_rotated = (
        barycentric_lagrangian_equal_weights(
            v1,
            rotated_v2,
            v3,
        )
    )

    assert np.allclose(
        original,
        0.0,
    )

    assert (
        independently_rotated
        > 0.0
    )


# ============================================================
# MOVING FRAME
# ============================================================


def test_zero_angles_leave_momenta_unchanged():
    rng = np.random.default_rng(
        72
    )

    m1 = rng.standard_normal(
        (
            6,
            2,
        )
    )

    m2 = rng.standard_normal(
        (
            6,
            2,
        )
    )

    m3 = rng.standard_normal(
        (
            6,
            2,
        )
    )

    (
        m1_hat,
        m2_hat,
        m3_hat,
    ) = rotate_momenta_to_moving_frame(
        m1=m1,
        m2=m2,
        m3=m3,
        time=0.8,
        theta2=0.0,
        theta3=0.0,
    )

    assert np.allclose(
        m1_hat,
        m1,
    )

    assert np.allclose(
        m2_hat,
        m2,
    )

    assert np.allclose(
        m3_hat,
        m3,
    )


def test_first_momentum_block_is_fixed_by_gauge():
    rng = np.random.default_rng(
        91
    )

    m1 = rng.standard_normal(
        (
            4,
            2,
        )
    )

    m2 = rng.standard_normal(
        (
            4,
            2,
        )
    )

    m3 = rng.standard_normal(
        (
            4,
            2,
        )
    )

    (
        m1_hat,
        _,
        _,
    ) = rotate_momenta_to_moving_frame(
        m1=m1,
        m2=m2,
        m3=m3,
        time=0.7,
        theta2=0.5,
        theta3=-0.3,
    )

    assert np.allclose(
        m1_hat,
        m1,
    )


def test_moving_frame_rotation_matches_direct_rotation():
    m1 = np.array(
        [
            2.0,
            1.0,
        ]
    )

    m2 = np.array(
        [
            1.0,
            2.0,
        ]
    )

    m3 = np.array(
        [
            -1.0,
            0.5,
        ]
    )

    time = 0.6
    theta2 = 0.8
    theta3 = -0.4

    (
        m1_hat,
        m2_hat,
        m3_hat,
    ) = rotate_momenta_to_moving_frame(
        m1=m1,
        m2=m2,
        m3=m3,
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    expected2 = (
        rotation_matrix(
            -time
            * theta2
        )
        @ m2
    )

    expected3 = (
        rotation_matrix(
            -time
            * theta3
        )
        @ m3
    )

    assert np.allclose(
        m1_hat,
        m1,
    )

    assert np.allclose(
        m2_hat,
        expected2,
    )

    assert np.allclose(
        m3_hat,
        expected3,
    )


# ============================================================
# RELATIVE MOMENTA
# ============================================================


def test_relative_momenta_sum_to_zero():
    rng = np.random.default_rng(
        13
    )

    m1 = rng.standard_normal(
        (
            10,
            2,
        )
    )

    m2 = rng.standard_normal(
        (
            10,
            2,
        )
    )

    m3 = rng.standard_normal(
        (
            10,
            2,
        )
    )

    (
        r1,
        r2,
        r3,
    ) = moving_frame_relative_momenta(
        m1=m1,
        m2=m2,
        m3=m3,
        time=0.4,
        theta2=0.7,
        theta3=-0.2,
    )

    assert np.allclose(
        r1 + r2 + r3,
        0.0,
        atol=1e-12,
    )


def test_numerator_is_nonnegative():
    rng = np.random.default_rng(
        204
    )

    m1 = rng.standard_normal(
        (
            9,
            2,
        )
    )

    m2 = rng.standard_normal(
        (
            9,
            2,
        )
    )

    m3 = rng.standard_normal(
        (
            9,
            2,
        )
    )

    numerator = (
        barycentric_momentum_numerator(
            m1=m1,
            m2=m2,
            m3=m3,
            time=0.55,
            theta2=0.4,
            theta3=-0.8,
        )
    )

    assert np.all(
        numerator >= -1e-14
    )


def test_numerator_zero_when_moving_frame_momenta_agree():
    """
    Construct ambient momenta from one common moving-frame
    momentum. Their invariant barycentric numerator must vanish.
    """

    common = np.array(
        [
            0.8,
            -1.1,
        ]
    )

    time = 0.7
    theta2 = 0.6
    theta3 = -0.4

    m1 = common

    m2 = (
        rotation_matrix(
            time
            * theta2
        )
        @ common
    )

    m3 = (
        rotation_matrix(
            time
            * theta3
        )
        @ common
    )

    numerator = (
        barycentric_momentum_numerator(
            m1=m1,
            m2=m2,
            m3=m3,
            time=time,
            theta2=theta2,
            theta3=theta3,
        )
    )

    assert np.allclose(
        numerator,
        0.0,
        atol=1e-12,
    )


# ============================================================
# PERSPECTIVE ACTION DENSITY
# ============================================================


def test_action_density_matches_rho_times_velocity_lagrangian():
    rho = 2.3

    v1 = np.array(
        [
            1.0,
            -0.5,
        ]
    )

    v2 = np.array(
        [
            0.2,
            1.3,
        ]
    )

    v3 = np.array(
        [
            -0.8,
            0.4,
        ]
    )

    m1 = (
        rho
        * v1
    )

    m2 = (
        rho
        * v2
    )

    m3 = (
        rho
        * v3
    )

    expected = (
        rho
        * barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )
    )

    result = (
        barycentric_action_density(
            rho=rho,
            m1=m1,
            m2=m2,
            m3=m3,
            time=0.4,
            theta2=0.0,
            theta3=0.0,
        )
    )

    assert np.allclose(
        result,
        expected,
        atol=1e-12,
    )


def test_action_density_scales_quadratically_in_momentum():
    rho = 1.7

    m1 = np.array(
        [
            1.0,
            0.0,
        ]
    )

    m2 = np.array(
        [
            0.0,
            1.0,
        ]
    )

    m3 = np.array(
        [
            -0.5,
            0.4,
        ]
    )

    value = (
        barycentric_action_density(
            rho=rho,
            m1=m1,
            m2=m2,
            m3=m3,
            time=0.3,
            theta2=0.4,
            theta3=-0.7,
        )
    )

    scale = 2.5

    scaled_value = (
        barycentric_action_density(
            rho=rho,
            m1=scale * m1,
            m2=scale * m2,
            m3=scale * m3,
            time=0.3,
            theta2=0.4,
            theta3=-0.7,
        )
    )

    assert np.allclose(
        scaled_value,
        scale**2 * value,
        atol=1e-12,
    )


def test_zero_density_zero_relative_momentum_has_zero_action():
    common = np.array(
        [
            1.0,
            -0.4,
        ]
    )

    result = (
        barycentric_action_density(
            rho=0.0,
            m1=common,
            m2=common,
            m3=common,
            time=0.0,
            theta2=0.0,
            theta3=0.0,
        )
    )

    assert np.allclose(
        result,
        0.0,
    )


def test_zero_density_nonzero_relative_momentum_has_infinite_action():
    m1 = np.array(
        [
            1.0,
            0.0,
        ]
    )

    m2 = np.array(
        [
            0.0,
            0.0,
        ]
    )

    m3 = np.array(
        [
            0.0,
            0.0,
        ]
    )

    result = (
        barycentric_action_density(
            rho=0.0,
            m1=m1,
            m2=m2,
            m3=m3,
            time=0.0,
            theta2=0.0,
            theta3=0.0,
        )
    )

    assert np.isinf(
        result
    )


def test_negative_density_is_rejected():
    zero = np.zeros(
        2
    )

    with pytest.raises(
        ValueError
    ):
        barycentric_action_density(
            rho=-1.0,
            m1=zero,
            m2=zero,
            m3=zero,
            time=0.0,
            theta2=0.0,
            theta3=0.0,
        )


# ============================================================
# DISCRETE COLLOCATED ACTION
# ============================================================


def test_discrete_action_zero_for_common_moving_frame_velocity():
    Nt = 3

    rho = np.ones(
        (
            Nt,
            4,
        )
    )

    common = np.array(
        [
            0.8,
            -0.3,
        ]
    )

    times = np.array(
        [
            0.0,
            0.5,
            1.0,
        ]
    )

    theta2 = 0.7
    theta3 = -0.4

    m1 = np.zeros(
        (
            Nt,
            4,
            2,
        )
    )

    m2 = np.zeros_like(
        m1
    )

    m3 = np.zeros_like(
        m1
    )

    for k in range(
        Nt
    ):

        m1[k, :, :] = common

        rotated2 = (
            rotation_matrix(
                times[k]
                * theta2
            )
            @ common
        )

        rotated3 = (
            rotation_matrix(
                times[k]
                * theta3
            )
            @ common
        )

        m2[k, :, :] = rotated2

        m3[k, :, :] = rotated3

    action = (
        barycentric_action(
            rho=rho,
            m1=m1,
            m2=m2,
            m3=m3,
            times=times,
            dt=0.5,
            cell_volume=0.2,
            theta2=theta2,
            theta3=theta3,
        )
    )

    assert np.allclose(
        action,
        0.0,
        atol=1e-12,
    )


def test_discrete_action_is_nonnegative():
    rng = np.random.default_rng(
        999
    )

    Nt = 3

    rho = (
        0.5
        +
        rng.random(
            (
                Nt,
                5,
            )
        )
    )

    m1 = rng.standard_normal(
        (
            Nt,
            5,
            2,
        )
    )

    m2 = rng.standard_normal(
        (
            Nt,
            5,
            2,
        )
    )

    m3 = rng.standard_normal(
        (
            Nt,
            5,
            2,
        )
    )

    action = (
        barycentric_action(
            rho=rho,
            m1=m1,
            m2=m2,
            m3=m3,
            times=np.array(
                [
                    0.0,
                    0.5,
                    1.0,
                ]
            ),
            dt=0.5,
            cell_volume=0.1,
            theta2=0.5,
            theta3=-0.2,
        )
    )

    assert np.isfinite(
        action
    )

    assert (
        action
        >= 0.0
    )


# ============================================================
# INPUT VALIDATION
# ============================================================


def test_mismatched_block_shapes_are_rejected():
    v1 = np.zeros(
        (
            4,
            2,
        )
    )

    v2 = np.zeros(
        (
            5,
            2,
        )
    )

    v3 = np.zeros(
        (
            4,
            2,
        )
    )

    with pytest.raises(
        ValueError
    ):
        barycentric_lagrangian_equal_weights(
            v1,
            v2,
            v3,
        )


def test_wrong_vector_dimension_is_rejected():
    v = np.zeros(
        (
            4,
            3,
        )
    )

    with pytest.raises(
        ValueError
    ):
        barycentric_lagrangian_equal_weights(
            v,
            v,
            v,
        )