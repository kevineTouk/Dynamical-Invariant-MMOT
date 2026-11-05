import numpy as np


# ============================================================
# BASIC 2D GENERATOR
# ============================================================


J2 = np.array(
    [
        [0.0, -1.0],
        [1.0,  0.0],
    ],
    dtype=float,
)


# ============================================================
# 2D ROTATIONS
# ============================================================


def rotation_matrix(angle):
    """
    Return the two-dimensional rotation matrix

        R(angle)
        =
        [[cos(angle), -sin(angle)],
         [sin(angle),  cos(angle)]].

    Parameters
    ----------
    angle : float
        Rotation angle in radians.

    Returns
    -------
    R : ndarray, shape (2, 2)
    """

    angle = float(
        angle
    )

    c = np.cos(
        angle
    )

    s = np.sin(
        angle
    )

    return np.array(
        [
            [c, -s],
            [s,  c],
        ],
        dtype=float,
    )


def inverse_rotation_matrix(angle):
    """
    Return

        R(angle)^{-1}
        =
        R(-angle)
        =
        R(angle)^T.
    """

    return rotation_matrix(
        -float(angle)
    )


# ============================================================
# SKEW GENERATORS
# ============================================================


def skew_block(theta):
    """
    Return

        theta * J,

    where

        J =
        [[0, -1],
         [1,  0]].
    """

    return (
        float(theta)
        * J2
    )


def build_block_skew(
    theta2,
    theta3,
):
    """
    Build the 6 x 6 block-diagonal skew matrix

        E
        =
        diag(
            0,
            theta2 * J,
            theta3 * J
        ).

    The first block is fixed by the diagonal gauge.

    Parameters
    ----------
    theta2 : float
        Constant angular velocity for marginal 2.

    theta3 : float
        Constant angular velocity for marginal 3.

    Returns
    -------
    E : ndarray, shape (6, 6)
    """

    E = np.zeros(
        (
            6,
            6,
        ),
        dtype=float,
    )

    E[
        2:4,
        2:4,
    ] = (
        float(theta2)
        * J2
    )

    E[
        4:6,
        4:6,
    ] = (
        float(theta3)
        * J2
    )

    return E


# ============================================================
# MOVING-FRAME ROTATIONS
# ============================================================


def build_block_rotation(
    time,
    theta2,
    theta3,
):
    """
    Build the moving-frame matrix

        Q_t
        =
        diag(
            I,
            R(t * theta2),
            R(t * theta3)
        ).

    We use the constant-generator parametrization

        Q_i(t)
        =
        exp(
            t * theta_i * J
        ).

    Therefore theta_i is both

    - the constant angular velocity on [0, 1], and
    - the accumulated rotation angle at time t = 1.

    Parameters
    ----------
    time : float
        Physical time in [0, 1].

    theta2, theta3 : float
        Terminal rotation angles in radians.

    Returns
    -------
    Q : ndarray, shape (6, 6)
    """

    time = float(
        time
    )

    Q = np.eye(
        6,
        dtype=float,
    )

    Q[
        2:4,
        2:4,
    ] = rotation_matrix(
        time
        * float(theta2)
    )

    Q[
        4:6,
        4:6,
    ] = rotation_matrix(
        time
        * float(theta3)
    )

    return Q


def build_inverse_block_rotation(
    time,
    theta2,
    theta3,
):
    """
    Build

        Q_t^{-1}
        =
        diag(
            I,
            R(-t * theta2),
            R(-t * theta3)
        ).

    Since Q_t is orthogonal,

        Q_t^{-1}
        =
        Q_t^T.
    """

    time = float(
        time
    )

    Q_inv = np.eye(
        6,
        dtype=float,
    )

    Q_inv[
        2:4,
        2:4,
    ] = inverse_rotation_matrix(
        time
        * float(theta2)
    )

    Q_inv[
        4:6,
        4:6,
    ] = inverse_rotation_matrix(
        time
        * float(theta3)
    )

    return Q_inv


# ============================================================
# APPLY SKEW FIELD
# ============================================================


def apply_block_skew(
    x,
    theta2,
    theta3,
):
    """
    Compute

        E x

    for

        E
        =
        diag(
            0,
            theta2 J,
            theta3 J
        ).

    Coordinates are ordered as

        x
        =
        (
            x1_1, x1_2,
            x2_1, x2_2,
            x3_1, x3_2
        ).

    Parameters
    ----------
    x : ndarray
        Array whose final axis has length 6.

    theta2, theta3 : float

    Returns
    -------
    Ex : ndarray
        Same shape as x.
    """

    x = np.asarray(
        x,
        dtype=float,
    )

    if x.shape[-1] != 6:
        raise ValueError(
            "The last axis of x must have length 6."
        )

    Ex = np.zeros_like(
        x
    )

    Ex[..., 2] = (
        -float(theta2)
        * x[..., 3]
    )

    Ex[..., 3] = (
        float(theta2)
        * x[..., 2]
    )

    Ex[..., 4] = (
        -float(theta3)
        * x[..., 5]
    )

    Ex[..., 5] = (
        float(theta3)
        * x[..., 4]
    )

    return Ex


# ============================================================
# APPLY MOVING FRAME TO 6D VECTORS
# ============================================================


def apply_block_rotation(
    vectors,
    time,
    theta2,
    theta3,
):
    """
    Apply Q_t to six-dimensional vectors.

    The last axis of `vectors` must have length 6.

    Parameters
    ----------
    vectors : ndarray
        Array with final axis of length 6.

    time : float

    theta2, theta3 : float

    Returns
    -------
    rotated : ndarray
        Same shape as vectors.
    """

    vectors = np.asarray(
        vectors,
        dtype=float,
    )

    if vectors.shape[-1] != 6:
        raise ValueError(
            "The last axis of vectors must have length 6."
        )

    result = np.array(
        vectors,
        dtype=float,
        copy=True,
    )

    angle2 = (
        float(time)
        * float(theta2)
    )

    angle3 = (
        float(time)
        * float(theta3)
    )

    c2 = np.cos(
        angle2
    )

    s2 = np.sin(
        angle2
    )

    c3 = np.cos(
        angle3
    )

    s3 = np.sin(
        angle3
    )

    x2 = vectors[..., 2]
    y2 = vectors[..., 3]

    x3 = vectors[..., 4]
    y3 = vectors[..., 5]

    result[..., 2] = (
        c2 * x2
        - s2 * y2
    )

    result[..., 3] = (
        s2 * x2
        + c2 * y2
    )

    result[..., 4] = (
        c3 * x3
        - s3 * y3
    )

    result[..., 5] = (
        s3 * x3
        + c3 * y3
    )

    return result


def apply_inverse_block_rotation(
    vectors,
    time,
    theta2,
    theta3,
):
    """
    Apply Q_t^{-1} to six-dimensional vectors.

    For the constant-generator parametrization,

        Q_t^{-1}
        =
        diag(
            I,
            R(-t theta2),
            R(-t theta3)
        ).

    This operation is required by the true invariant MMOT
    action

        L(
            Q_t^{-1} m / rho
        ).

    Parameters
    ----------
    vectors : ndarray
        Array with final axis of length 6.

    time : float

    theta2, theta3 : float

    Returns
    -------
    rotated : ndarray
        Same shape as vectors.
    """

    return apply_block_rotation(
        vectors=vectors,
        time=time,
        theta2=-float(theta2),
        theta3=-float(theta3),
    )


# ============================================================
# APPLY MOVING FRAME BLOCK BY BLOCK
# ============================================================


def rotate_three_blocks(
    block1,
    block2,
    block3,
    time,
    theta2,
    theta3,
    inverse=False,
):
    """
    Rotate three R^2-valued fields block by block.

    This helper is useful for the barycentric MMOT action,
    where the three momentum blocks must be expressed in the
    same moving frame before their relative velocities are
    compared.

    Parameters
    ----------
    block1, block2, block3 : ndarray
        Arrays with identical shape (..., 2).

    time : float

    theta2, theta3 : float

    inverse : bool
        If False, apply Q_t.

        If True, apply Q_t^{-1}.

    Returns
    -------
    rotated1, rotated2, rotated3 : ndarray
        Arrays with the same shapes as the inputs.
    """

    block1 = np.asarray(
        block1,
        dtype=float,
    )

    block2 = np.asarray(
        block2,
        dtype=float,
    )

    block3 = np.asarray(
        block3,
        dtype=float,
    )

    if block1.shape != block2.shape:
        raise ValueError(
            "block1 and block2 must have the same shape."
        )

    if block1.shape != block3.shape:
        raise ValueError(
            "block1 and block3 must have the same shape."
        )

    if block1.shape[-1] != 2:
        raise ValueError(
            "The last axis of each block must have length 2."
        )

    if inverse:

        angle2 = (
            -float(time)
            * float(theta2)
        )

        angle3 = (
            -float(time)
            * float(theta3)
        )

    else:

        angle2 = (
            float(time)
            * float(theta2)
        )

        angle3 = (
            float(time)
            * float(theta3)
        )

    R2 = rotation_matrix(
        angle2
    )

    R3 = rotation_matrix(
        angle3
    )

    rotated1 = np.array(
        block1,
        dtype=float,
        copy=True,
    )

    rotated2 = np.einsum(
        "...j,ij->...i",
        block2,
        R2,
    )

    rotated3 = np.einsum(
        "...j,ij->...i",
        block3,
        R3,
    )

    return (
        rotated1,
        rotated2,
        rotated3,
    )