import numpy as np


def gradient_cell_to_faces(phi, h):
    """
    Discrete spatial gradient of a cell-centered scalar field.

    If phi has shape

        (N1, ..., ND),

    then the component of grad(phi) in direction r lives on
    the interior faces normal to direction r and has shape

        (N1, ..., Nr - 1, ..., ND).

    We use the forward difference

        (G_h phi)_{j+1/2 e_r}
            = (phi_{j+e_r} - phi_j) / h.

    Parameters
    ----------
    phi : ndarray
        Cell-centered scalar field.

    h : float
        Spatial mesh size.

    Returns
    -------
    grad : list of ndarray
        One face-centered array for each spatial direction.
    """

    phi = np.asarray(phi, dtype=float)

    if h <= 0:
        raise ValueError("h must be positive.")

    grad = []

    for axis in range(phi.ndim):
        grad_axis = np.diff(phi, axis=axis) / h
        grad.append(grad_axis)

    return grad


def divergence_faces_to_cells(flux, cell_shape, h):
    """
    Discrete finite-volume divergence of a face-centered vector field.

    The flux in direction r is stored only on interior faces.
    Exterior boundary fluxes are set to zero.

    The sign convention is chosen so that

        <G_h phi, m> = - <phi, D_h m>

    with the standard Euclidean array inner products.

    Parameters
    ----------
    flux : list of ndarray
        flux[r] is the component normal to direction r,
        stored on interior faces.

    cell_shape : tuple
        Shape of the cell-centered grid.

    h : float
        Spatial mesh size.

    Returns
    -------
    div : ndarray
        Cell-centered discrete divergence.
    """

    if h <= 0:
        raise ValueError("h must be positive.")

    ndim = len(cell_shape)

    if len(flux) != ndim:
        raise ValueError(
            "The number of flux components must equal "
            "the spatial dimension."
        )

    div = np.zeros(cell_shape, dtype=float)

    for axis in range(ndim):
        f = np.asarray(flux[axis], dtype=float)

        expected_shape = list(cell_shape)
        expected_shape[axis] -= 1
        expected_shape = tuple(expected_shape)

        if f.shape != expected_shape:
            raise ValueError(
                f"Flux component {axis} has shape {f.shape}, "
                f"but expected {expected_shape}."
            )

        left = [slice(None)] * ndim
        right = [slice(None)] * ndim

        left[axis] = slice(0, cell_shape[axis] - 1)
        right[axis] = slice(1, cell_shape[axis])

        div[tuple(left)] += f / h
        div[tuple(right)] -= f / h

    return div


def time_difference(rho, dt):
    """
    Forward difference in time.

    If rho has shape

        (Nt + 1, ...),

    then

        (D_t rho)^k
            = (rho^{k+1} - rho^k) / dt,

    and the result has shape

        (Nt, ...).

    Parameters
    ----------
    rho : ndarray
        Time-dependent field with time as the first axis.

    dt : float
        Time step.

    Returns
    -------
    drho : ndarray
        Forward time difference.
    """

    rho = np.asarray(rho, dtype=float)

    if dt <= 0:
        raise ValueError("dt must be positive.")

    if rho.shape[0] < 2:
        raise ValueError(
            "rho must contain at least two time levels."
        )

    return np.diff(rho, axis=0) / dt


def time_difference_adjoint(phi, dt):
    """
    Euclidean adjoint of the forward time-difference operator.

    If

        D_t rho = (rho^{k+1} - rho^k) / dt,

    then D_t^* is defined by

        <D_t rho, phi>
            = <rho, D_t^* phi>.

    If phi has shape

        (Nt, ...),

    then D_t^* phi has shape

        (Nt + 1, ...).

    Parameters
    ----------
    phi : ndarray
        Field defined on the Nt time intervals.

    dt : float
        Time step.

    Returns
    -------
    adj : ndarray
        The discrete adjoint D_t^* phi.
    """

    phi = np.asarray(phi, dtype=float)

    if dt <= 0:
        raise ValueError("dt must be positive.")

    Nt = phi.shape[0]

    if Nt < 1:
        raise ValueError(
            "phi must contain at least one time interval."
        )

    adj = np.zeros(
        (Nt + 1,) + phi.shape[1:],
        dtype=float,
    )

    adj[0] = -phi[0] / dt

    if Nt > 1:
        adj[1:Nt] = (
            phi[:-1] - phi[1:]
        ) / dt

    adj[Nt] = phi[-1] / dt

    return adj