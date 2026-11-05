import numpy as np

from invariant_mmot.geometry import (
    J2,
    rotation_matrix,
    inverse_rotation_matrix,
    skew_block,
    build_block_skew,
    build_block_rotation,
    build_inverse_block_rotation,
    apply_block_skew,
    apply_block_rotation,
    apply_inverse_block_rotation,
    rotate_three_blocks,
)


def test_J2_is_skew_symmetric():
    assert np.allclose(
        J2.T,
        -J2,
    )


def test_skew_block_is_skew_symmetric():
    theta = 0.7

    E = skew_block(
        theta
    )

    assert E.shape == (
        2,
        2,
    )

    assert np.allclose(
        E.T,
        -E,
    )


def test_block_skew_is_skew_symmetric():
    theta2 = 0.3
    theta3 = -0.6

    E = build_block_skew(
        theta2,
        theta3,
    )

    assert E.shape == (
        6,
        6,
    )

    assert np.allclose(
        E.T,
        -E,
    )


def test_first_marginal_is_fixed():
    theta2 = 0.3
    theta3 = -0.6

    E = build_block_skew(
        theta2,
        theta3,
    )

    assert np.allclose(
        E[0:2, :],
        0.0,
    )

    assert np.allclose(
        E[:, 0:2],
        0.0,
    )


def test_apply_block_skew_matches_matrix_product():
    theta2 = 0.4
    theta3 = -0.2

    x = np.array(
        [
            1.0,
            -2.0,
            0.5,
            3.0,
            -1.5,
            2.0,
        ]
    )

    E = build_block_skew(
        theta2,
        theta3,
    )

    expected = (
        E
        @ x
    )

    result = apply_block_skew(
        x,
        theta2,
        theta3,
    )

    assert np.allclose(
        result,
        expected,
    )


# ============================================================
# 2D ROTATION MATRIX
# ============================================================


def test_rotation_matrix_zero_is_identity():
    R = rotation_matrix(
        0.0
    )

    assert np.allclose(
        R,
        np.eye(2),
    )


def test_rotation_matrix_pi_over_two():
    R = rotation_matrix(
        np.pi / 2.0
    )

    expected = np.array(
        [
            [0.0, -1.0],
            [1.0, 0.0],
        ]
    )

    assert np.allclose(
        R,
        expected,
        atol=1e-12,
    )


def test_rotation_matrix_is_orthogonal():
    angle = 0.73

    R = rotation_matrix(
        angle
    )

    assert np.allclose(
        R.T @ R,
        np.eye(2),
        atol=1e-12,
    )


def test_rotation_matrix_has_determinant_one():
    angle = -1.13

    R = rotation_matrix(
        angle
    )

    assert np.allclose(
        np.linalg.det(R),
        1.0,
        atol=1e-12,
    )


def test_inverse_rotation_matrix():
    angle = 0.91

    R = rotation_matrix(
        angle
    )

    R_inv = inverse_rotation_matrix(
        angle
    )

    assert np.allclose(
        R_inv,
        R.T,
        atol=1e-12,
    )

    assert np.allclose(
        R_inv @ R,
        np.eye(2),
        atol=1e-12,
    )


# ============================================================
# BLOCK MOVING FRAME
# ============================================================


def test_block_rotation_at_time_zero_is_identity():
    Q = build_block_rotation(
        time=0.0,
        theta2=0.4,
        theta3=-0.7,
    )

    assert Q.shape == (
        6,
        6,
    )

    assert np.allclose(
        Q,
        np.eye(6),
        atol=1e-12,
    )


def test_block_rotation_preserves_first_marginal():
    Q = build_block_rotation(
        time=0.6,
        theta2=0.4,
        theta3=-0.7,
    )

    assert np.allclose(
        Q[0:2, 0:2],
        np.eye(2),
    )

    assert np.allclose(
        Q[0:2, 2:6],
        0.0,
    )

    assert np.allclose(
        Q[2:6, 0:2],
        0.0,
    )


def test_block_rotation_is_orthogonal():
    Q = build_block_rotation(
        time=0.37,
        theta2=0.8,
        theta3=-0.45,
    )

    assert np.allclose(
        Q.T @ Q,
        np.eye(6),
        atol=1e-12,
    )


def test_inverse_block_rotation():
    time = 0.63
    theta2 = 0.9
    theta3 = -0.5

    Q = build_block_rotation(
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    Q_inv = build_inverse_block_rotation(
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    assert np.allclose(
        Q_inv,
        Q.T,
        atol=1e-12,
    )

    assert np.allclose(
        Q_inv @ Q,
        np.eye(6),
        atol=1e-12,
    )


def test_block_rotation_at_time_one_matches_terminal_angles():
    theta2 = np.pi / 6.0
    theta3 = -np.pi / 4.0

    Q = build_block_rotation(
        time=1.0,
        theta2=theta2,
        theta3=theta3,
    )

    assert np.allclose(
        Q[2:4, 2:4],
        rotation_matrix(theta2),
        atol=1e-12,
    )

    assert np.allclose(
        Q[4:6, 4:6],
        rotation_matrix(theta3),
        atol=1e-12,
    )


# ============================================================
# dQ/dt = E Q
# ============================================================


def test_block_rotation_time_derivative_matches_generator():
    """
    Check numerically that

        dQ_t / dt = E Q_t

    for the constant-generator parametrization.
    """

    time = 0.41
    theta2 = 0.7
    theta3 = -0.35

    epsilon = 1e-7

    Q_plus = build_block_rotation(
        time=(
            time
            + epsilon
        ),
        theta2=theta2,
        theta3=theta3,
    )

    Q_minus = build_block_rotation(
        time=(
            time
            - epsilon
        ),
        theta2=theta2,
        theta3=theta3,
    )

    numerical_derivative = (
        Q_plus
        - Q_minus
    ) / (
        2.0
        * epsilon
    )

    E = build_block_skew(
        theta2,
        theta3,
    )

    Q = build_block_rotation(
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    expected = (
        E
        @ Q
    )

    assert np.allclose(
        numerical_derivative,
        expected,
        rtol=1e-7,
        atol=1e-8,
    )


# ============================================================
# APPLY MOVING FRAME
# ============================================================


def test_apply_block_rotation_matches_matrix_product():
    time = 0.4
    theta2 = 0.6
    theta3 = -0.3

    vector = np.array(
        [
            1.0,
            -2.0,
            0.5,
            3.0,
            -1.5,
            2.0,
        ]
    )

    Q = build_block_rotation(
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    expected = (
        Q
        @ vector
    )

    result = apply_block_rotation(
        vectors=vector,
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    assert np.allclose(
        result,
        expected,
        atol=1e-12,
    )


def test_apply_inverse_block_rotation_matches_matrix_product():
    time = 0.4
    theta2 = 0.6
    theta3 = -0.3

    vector = np.array(
        [
            1.0,
            -2.0,
            0.5,
            3.0,
            -1.5,
            2.0,
        ]
    )

    Q_inv = (
        build_inverse_block_rotation(
            time=time,
            theta2=theta2,
            theta3=theta3,
        )
    )

    expected = (
        Q_inv
        @ vector
    )

    result = (
        apply_inverse_block_rotation(
            vectors=vector,
            time=time,
            theta2=theta2,
            theta3=theta3,
        )
    )

    assert np.allclose(
        result,
        expected,
        atol=1e-12,
    )


def test_forward_then_inverse_rotation_recovers_vector():
    time = 0.81
    theta2 = 0.42
    theta3 = -0.91

    vector = np.array(
        [
            1.2,
            -0.7,
            2.1,
            0.3,
            -1.4,
            1.8,
        ]
    )

    rotated = apply_block_rotation(
        vectors=vector,
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    recovered = (
        apply_inverse_block_rotation(
            vectors=rotated,
            time=time,
            theta2=theta2,
            theta3=theta3,
        )
    )

    assert np.allclose(
        recovered,
        vector,
        atol=1e-12,
    )


def test_apply_block_rotation_preserves_norm():
    rng = np.random.default_rng(
        2026
    )

    vectors = rng.standard_normal(
        (
            7,
            6,
        )
    )

    rotated = apply_block_rotation(
        vectors=vectors,
        time=0.63,
        theta2=0.7,
        theta3=-0.2,
    )

    original_norms = np.sum(
        vectors**2,
        axis=-1,
    )

    rotated_norms = np.sum(
        rotated**2,
        axis=-1,
    )

    assert np.allclose(
        rotated_norms,
        original_norms,
        atol=1e-12,
    )


# ============================================================
# THREE-BLOCK HELPER
# ============================================================


def test_rotate_three_blocks_forward():
    block1 = np.array(
        [
            [1.0, 2.0],
            [-1.0, 0.5],
        ]
    )

    block2 = np.array(
        [
            [2.0, 0.0],
            [0.0, 1.0],
        ]
    )

    block3 = np.array(
        [
            [1.0, -1.0],
            [2.0, 3.0],
        ]
    )

    time = 0.5
    theta2 = 0.6
    theta3 = -0.8

    (
        rotated1,
        rotated2,
        rotated3,
    ) = rotate_three_blocks(
        block1=block1,
        block2=block2,
        block3=block3,
        time=time,
        theta2=theta2,
        theta3=theta3,
        inverse=False,
    )

    expected2 = np.einsum(
        "...j,ij->...i",
        block2,
        rotation_matrix(
            time
            * theta2
        ),
    )

    expected3 = np.einsum(
        "...j,ij->...i",
        block3,
        rotation_matrix(
            time
            * theta3
        ),
    )

    assert np.allclose(
        rotated1,
        block1,
    )

    assert np.allclose(
        rotated2,
        expected2,
    )

    assert np.allclose(
        rotated3,
        expected3,
    )


def test_rotate_three_blocks_inverse():
    rng = np.random.default_rng(
        1234
    )

    block1 = rng.standard_normal(
        (
            4,
            2,
        )
    )

    block2 = rng.standard_normal(
        (
            4,
            2,
        )
    )

    block3 = rng.standard_normal(
        (
            4,
            2,
        )
    )

    time = 0.72
    theta2 = 0.37
    theta3 = -0.64

    (
        forward1,
        forward2,
        forward3,
    ) = rotate_three_blocks(
        block1=block1,
        block2=block2,
        block3=block3,
        time=time,
        theta2=theta2,
        theta3=theta3,
        inverse=False,
    )

    (
        recovered1,
        recovered2,
        recovered3,
    ) = rotate_three_blocks(
        block1=forward1,
        block2=forward2,
        block3=forward3,
        time=time,
        theta2=theta2,
        theta3=theta3,
        inverse=True,
    )

    assert np.allclose(
        recovered1,
        block1,
        atol=1e-12,
    )

    assert np.allclose(
        recovered2,
        block2,
        atol=1e-12,
    )

    assert np.allclose(
        recovered3,
        block3,
        atol=1e-12,
    )