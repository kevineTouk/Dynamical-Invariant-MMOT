import numpy as np


def marginalize_terminal_density(
    rho_terminal,
    marginal_index,
    h,
):
    """
    Compute one 2D marginal of a 6D terminal joint density.

    The product coordinates are ordered as

        (
            x1_1, x1_2,
            x2_1, x2_2,
            x3_1, x3_2
        ).

    For example,

        marginal_index = 0

    computes the marginal associated with x1 by integrating
    over the four coordinates belonging to x2 and x3.

    Parameters
    ----------
    rho_terminal : ndarray
        Terminal joint density with shape

            (N1, N1, N2, N2, N3, N3)

        or, in the equal-grid case,

            (N, N, N, N, N, N).

    marginal_index : int
        Which marginal to compute:

            0 -> marginal in x1,
            1 -> marginal in x2,
            2 -> marginal in x3.

    h : float
        Spatial mesh size.

    Returns
    -------
    mu : ndarray
        Two-dimensional marginal density.
    """

    rho_terminal = np.asarray(
        rho_terminal,
        dtype=float,
    )

    if rho_terminal.ndim != 6:
        raise ValueError(
            "rho_terminal must be a 6D array."
        )

    if marginal_index not in (0, 1, 2):
        raise ValueError(
            "marginal_index must be 0, 1, or 2."
        )

    if h <= 0:
        raise ValueError(
            "h must be positive."
        )

    keep_axes = (
        2 * marginal_index,
        2 * marginal_index + 1,
    )

    sum_axes = tuple(
        axis
        for axis in range(6)
        if axis not in keep_axes
    )

    # We integrate over four spatial coordinates.
    return (
        h**4
        * np.sum(
            rho_terminal,
            axis=sum_axes,
        )
    )


def marginal_adjoint(
    psi,
    marginal_index,
    product_shape,
    h,
):
    """
    Euclidean adjoint of the discrete marginalization operator.

    If

        T_i rho
        =
        h^4 * sum_{other four coordinates} rho,

    then the Euclidean adjoint satisfies

        <T_i rho, psi>
        =
        <rho, T_i^* psi>.

    Therefore T_i^* lifts the 2D field psi to the full
    six-dimensional product grid and multiplies it by h^4.

    Parameters
    ----------
    psi : ndarray
        Two-dimensional dual field for one marginal constraint.

    marginal_index : int
        0, 1, or 2.

    product_shape : tuple
        Shape of the six-dimensional joint density.

    h : float
        Spatial mesh size.

    Returns
    -------
    lifted : ndarray
        Six-dimensional field with shape product_shape.
    """

    psi = np.asarray(
        psi,
        dtype=float,
    )

    if len(product_shape) != 6:
        raise ValueError(
            "product_shape must have length 6."
        )

    if marginal_index not in (0, 1, 2):
        raise ValueError(
            "marginal_index must be 0, 1, or 2."
        )

    if h <= 0:
        raise ValueError(
            "h must be positive."
        )

    axis0 = 2 * marginal_index
    axis1 = axis0 + 1

    expected_shape = (
        product_shape[axis0],
        product_shape[axis1],
    )

    if psi.shape != expected_shape:
        raise ValueError(
            f"psi has shape {psi.shape}, "
            f"but expected {expected_shape}."
        )

    reshape_shape = [1] * 6
    reshape_shape[axis0] = psi.shape[0]
    reshape_shape[axis1] = psi.shape[1]

    lifted = np.broadcast_to(
        psi.reshape(reshape_shape),
        product_shape,
    )

    return h**4 * lifted

def marginal_l2_adjoint(
    psi,
    marginal_index,
    product_shape,
    h,
):
    """
    Euclidean adjoint of the discrete marginalization operator.

    If

        T_i rho
        =
        h^4 * sum_{other four coordinates} rho,

    then the Euclidean adjoint satisfies

        <T_i rho, psi>
        =
        <rho, T_i^* psi>.

    Therefore T_i^* lifts the 2D field psi to the full
    six-dimensional product grid and multiplies it by h^4.

    Parameters
    ----------
    psi : ndarray
        Two-dimensional dual field for one marginal constraint.

    marginal_index : int
        0, 1, or 2.

    product_shape : tuple
        Shape of the six-dimensional joint density.

    h : float
        Spatial mesh size.

    Returns
    -------
    lifted : ndarray
        Six-dimensional field with shape product_shape.
    """

    psi = np.asarray(
        psi,
        dtype=float,
    )

    if len(product_shape) != 6:
        raise ValueError(
            "product_shape must have length 6."
        )

    if marginal_index not in (0, 1, 2):
        raise ValueError(
            "marginal_index must be 0, 1, or 2."
        )

    if h <= 0:
        raise ValueError(
            "h must be positive."
        )

    axis0 = 2 * marginal_index
    axis1 = axis0 + 1

    expected_shape = (
        product_shape[axis0],
        product_shape[axis1],
    )

    if psi.shape != expected_shape:
        raise ValueError(
            f"psi has shape {psi.shape}, "
            f"but expected {expected_shape}."
        )

    reshape_shape = [1] * 6
    reshape_shape[axis0] = psi.shape[0]
    reshape_shape[axis1] = psi.shape[1]

    lifted = np.broadcast_to(
        psi.reshape(reshape_shape),
        product_shape,
    )

    return lifted



def terminal_marginal_residuals(
    rho_terminal,
    target_marginals,
    h,
):
    """
    Compute the three terminal marginal residuals

        T_i rho_terminal - mu_i.

    Parameters
    ----------
    rho_terminal : ndarray
        Six-dimensional terminal joint density.

    target_marginals : sequence of length 3
        Target marginal densities [mu1, mu2, mu3].

    h : float
        Spatial mesh size.

    Returns
    -------
    residuals : list of ndarray
        Three two-dimensional marginal residuals.
    """

    if len(target_marginals) != 3:
        raise ValueError(
            "target_marginals must contain exactly three marginals."
        )

    residuals = []

    for i in range(3):
        current = marginalize_terminal_density(
            rho_terminal,
            i,
            h,
        )

        target = np.asarray(
            target_marginals[i],
            dtype=float,
        )

        if current.shape != target.shape:
            raise ValueError(
                f"Target marginal {i} has shape "
                f"{target.shape}, but expected "
                f"{current.shape}."
            )

        residuals.append(
            current - target
        )

    return residuals