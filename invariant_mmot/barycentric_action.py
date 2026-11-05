import numpy as np

from invariant_mmot.geometry import (
    rotate_three_blocks,
)


# ============================================================
# VALIDATION
# ============================================================


def _validate_three_blocks(
    block1,
    block2,
    block3,
):
    """
    Validate three collocated R^2-valued fields.

    Each block must have the same shape and its final axis must
    have length 2.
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

    if block1.ndim < 1:
        raise ValueError(
            "Each block must have at least one dimension."
        )

    if block1.shape[-1] != 2:
        raise ValueError(
            "The last axis of each block must have length 2."
        )

    return (
        block1,
        block2,
        block3,
    )


# ============================================================
# EQUAL-WEIGHT BARYCENTRIC LAGRANGIAN
# ============================================================


def barycentric_lagrangian_equal_weights(
    v1,
    v2,
    v3,
):
    """
    Evaluate the equal-weight quadratic barycentric Lagrangian

        L(v1, v2, v3)
        =
        (1 / 2)
        sum_{i,j=1}^3
            lambda_i lambda_j
            |v_i - v_j|^2,

    with

        lambda_1
        =
        lambda_2
        =
        lambda_3
        =
        1 / 3.

    Equivalently,

        L(v1, v2, v3)
        =
        (1 / 3)
        sum_i
            |v_i - v_bar|^2,

    where

        v_bar
        =
        (v1 + v2 + v3) / 3.

    Parameters
    ----------
    v1, v2, v3 : ndarray
        Collocated R^2-valued fields with identical shape
        (..., 2).

    Returns
    -------
    value : ndarray
        Lagrangian value at each collocated point, with shape
        equal to the common input shape without its final
        vector axis.
    """

    (
        v1,
        v2,
        v3,
    ) = _validate_three_blocks(
        v1,
        v2,
        v3,
    )

    mean_velocity = (
        v1
        + v2
        + v3
    ) / 3.0

    deviation1 = (
        v1
        - mean_velocity
    )

    deviation2 = (
        v2
        - mean_velocity
    )

    deviation3 = (
        v3
        - mean_velocity
    )

    value = (
        (
            np.sum(
                deviation1**2,
                axis=-1,
            )
            +
            np.sum(
                deviation2**2,
                axis=-1,
            )
            +
            np.sum(
                deviation3**2,
                axis=-1,
            )
        )
        / 3.0
    )

    return value


# ============================================================
# PAIRWISE FORM
# ============================================================


def barycentric_lagrangian_pairwise_equal_weights(
    v1,
    v2,
    v3,
):
    """
    Evaluate the same equal-weight barycentric Lagrangian using

        L
        =
        (1 / 9)
        (
            |v1 - v2|^2
            +
            |v1 - v3|^2
            +
            |v2 - v3|^2
        ).

    This function is mainly useful for testing the algebraic
    equivalence of the two representations.
    """

    (
        v1,
        v2,
        v3,
    ) = _validate_three_blocks(
        v1,
        v2,
        v3,
    )

    value = (
        (
            np.sum(
                (v1 - v2)**2,
                axis=-1,
            )
            +
            np.sum(
                (v1 - v3)**2,
                axis=-1,
            )
            +
            np.sum(
                (v2 - v3)**2,
                axis=-1,
            )
        )
        / 9.0
    )

    return value


# ============================================================
# MOVING-FRAME MOMENTA
# ============================================================


def rotate_momenta_to_moving_frame(
    m1,
    m2,
    m3,
    time,
    theta2,
    theta3,
):
    """
    Express the three momentum blocks in the moving frame.

    We use

        Q_t
        =
        diag(
            I,
            R(t theta2),
            R(t theta3)
        ),

    and return

        hat m_i
        =
        Q_{i,t}^{-1} m_i.

    The first marginal is fixed by the diagonal gauge.

    Parameters
    ----------
    m1, m2, m3 : ndarray
        Collocated momentum blocks with identical shape
        (..., 2).

    time : float
        Time in [0, 1].

    theta2, theta3 : float
        Terminal rotation angles in radians.

    Returns
    -------
    m1_hat, m2_hat, m3_hat : ndarray
        Momentum blocks represented in the moving frame.
    """

    (
        m1,
        m2,
        m3,
    ) = _validate_three_blocks(
        m1,
        m2,
        m3,
    )

    return rotate_three_blocks(
        block1=m1,
        block2=m2,
        block3=m3,
        time=time,
        theta2=theta2,
        theta3=theta3,
        inverse=True,
    )


# ============================================================
# RELATIVE MOVING-FRAME MOMENTA
# ============================================================


def moving_frame_relative_momenta(
    m1,
    m2,
    m3,
    time,
    theta2,
    theta3,
):
    """
    Compute

        hat m_i - mean(hat m),

    where

        hat m_i
        =
        Q_{i,t}^{-1} m_i.

    These relative momenta are exactly the components penalized
    by the quadratic barycentric action.
    """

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

    mean_momentum = (
        m1_hat
        + m2_hat
        + m3_hat
    ) / 3.0

    relative1 = (
        m1_hat
        - mean_momentum
    )

    relative2 = (
        m2_hat
        - mean_momentum
    )

    relative3 = (
        m3_hat
        - mean_momentum
    )

    return (
        relative1,
        relative2,
        relative3,
    )


# ============================================================
# NUMERATOR OF THE PERSPECTIVE ACTION
# ============================================================


def barycentric_momentum_numerator(
    m1,
    m2,
    m3,
    time,
    theta2,
    theta3,
):
    """
    Compute the numerator

        N_theta(m)
        =
        (1 / 3)
        sum_i
            |hat m_i - mean(hat m)|^2,

    so that the perspective action density is

        N_theta(m) / rho.

    This quantity is nonnegative and vanishes precisely when
    all three moving-frame momenta agree.
    """

    (
        relative1,
        relative2,
        relative3,
    ) = moving_frame_relative_momenta(
        m1=m1,
        m2=m2,
        m3=m3,
        time=time,
        theta2=theta2,
        theta3=theta3,
    )

    numerator = (
        (
            np.sum(
                relative1**2,
                axis=-1,
            )
            +
            np.sum(
                relative2**2,
                axis=-1,
            )
            +
            np.sum(
                relative3**2,
                axis=-1,
            )
        )
        / 3.0
    )

    return numerator


# ============================================================
# PERSPECTIVE ACTION DENSITY
# ============================================================


def barycentric_action_density(
    rho,
    m1,
    m2,
    m3,
    time,
    theta2,
    theta3,
):
    """
    Evaluate the invariant barycentric perspective

        rho
        L(
            Q_t^{-1} m / rho
        )

    in the equivalent form

        (1 / (3 rho))
        sum_i
            |hat m_i - mean(hat m)|^2.

    At rho = 0 we use the lower-semicontinuous perspective
    convention:

        value = 0

    if the barycentric momentum numerator is also zero, and

        value = +infinity

    otherwise.

    Parameters
    ----------
    rho : ndarray or float
        Nonnegative density.

    m1, m2, m3 : ndarray
        Collocated momentum blocks of shape (..., 2).

    time : float

    theta2, theta3 : float

    Returns
    -------
    value : ndarray
        Action density with the same scalar shape as rho.
    """

    (
        m1,
        m2,
        m3,
    ) = _validate_three_blocks(
        m1,
        m2,
        m3,
    )

    scalar_shape = (
        m1.shape[:-1]
    )

    rho = np.asarray(
        rho,
        dtype=float,
    )

    try:
        rho = np.broadcast_to(
            rho,
            scalar_shape,
        )
    except ValueError as exc:
        raise ValueError(
            "rho must be broadcastable to the scalar "
            "shape of the momentum fields."
        ) from exc

    if np.any(
        rho < 0.0
    ):
        raise ValueError(
            "rho must be nonnegative."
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

    value = np.empty_like(
        numerator,
        dtype=float,
    )

    positive = (
        rho > 0.0
    )

    value[
        positive
    ] = (
        numerator[
            positive
        ]
        /
        rho[
            positive
        ]
    )

    zero_density = (
        ~positive
    )

    zero_numerator = np.isclose(
        numerator,
        0.0,
        rtol=0.0,
        atol=1e-14,
    )

    value[
        zero_density
        &
        zero_numerator
    ] = 0.0

    value[
        zero_density
        &
        ~zero_numerator
    ] = np.inf

    return value


# ============================================================
# DISCRETE SPACE-TIME ACTION
# ============================================================


def barycentric_action(
    rho,
    m1,
    m2,
    m3,
    times,
    dt,
    cell_volume=1.0,
    theta2=0.0,
    theta3=0.0,
):
    """
    Compute a simple collocated discrete approximation of

        integral
            rho
            L(
                Q_t^{-1} m / rho
            )
        dx dt.

    IMPORTANT
    ---------
    This routine assumes that rho and all three momentum blocks
    are already collocated.

    It is NOT yet the staggered-grid action used by the finite-
    volume solver.

    Parameters
    ----------
    rho : ndarray
        Shape

            (Nt,) + spatial_shape.

    m1, m2, m3 : ndarray
        Shape

            (Nt,) + spatial_shape + (2,).

    times : ndarray
        Shape (Nt,). These are the times at which the collocated
        momentum and density are represented.

    dt : float
        Time-step weight.

    cell_volume : float, optional
        Spatial quadrature weight.

    theta2, theta3 : float
        Terminal rotation angles.

    Returns
    -------
    action : float
    """

    rho = np.asarray(
        rho,
        dtype=float,
    )

    m1 = np.asarray(
        m1,
        dtype=float,
    )

    m2 = np.asarray(
        m2,
        dtype=float,
    )

    m3 = np.asarray(
        m3,
        dtype=float,
    )

    times = np.asarray(
        times,
        dtype=float,
    )

    if dt <= 0.0:
        raise ValueError(
            "dt must be positive."
        )

    if cell_volume <= 0.0:
        raise ValueError(
            "cell_volume must be positive."
        )

    if rho.ndim < 1:
        raise ValueError(
            "rho must contain a time axis."
        )

    Nt = (
        rho.shape[0]
    )

    expected_momentum_shape = (
        rho.shape
        + (2,)
    )

    for momentum in (
        m1,
        m2,
        m3,
    ):
        if momentum.shape != expected_momentum_shape:
            raise ValueError(
                "Each momentum block must have shape "
                "rho.shape + (2,)."
            )

    if times.shape != (
        Nt,
    ):
        raise ValueError(
            "times must have shape (Nt,)."
        )

    total = 0.0

    for k in range(
        Nt
    ):

        density = (
            barycentric_action_density(
                rho=rho[k],
                m1=m1[k],
                m2=m2[k],
                m3=m3[k],
                time=times[k],
                theta2=theta2,
                theta3=theta3,
            )
        )

        if np.any(
            np.isinf(
                density
            )
        ):
            return np.inf

        total += float(
            np.sum(
                density
            )
        )

    return float(
        dt
        * cell_volume
        * total
    )