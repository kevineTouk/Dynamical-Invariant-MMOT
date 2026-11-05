import numpy as np


def time_average(rho):
    """
    Average a time-dependent cell-centered field onto time intervals.

    If rho has shape

        (Nt + 1, ...),

    then

        (M_t rho)^k
            = 0.5 * (rho^k + rho^{k+1}),

    and the result has shape

        (Nt, ...).

    Parameters
    ----------
    rho : ndarray
        Field defined at Nt + 1 time levels.

    Returns
    -------
    avg : ndarray
        Field defined at the Nt time midpoints.
    """

    rho = np.asarray(rho, dtype=float)

    if rho.shape[0] < 2:
        raise ValueError(
            "rho must contain at least two time levels."
        )

    return 0.5 * (
        rho[:-1] + rho[1:]
    )


def time_average_adjoint(a):
    """
    Euclidean adjoint of the time-averaging operator.

    The operator M_t is

        (M_t rho)^k
            = 0.5 * (rho^k + rho^{k+1}).

    Its adjoint satisfies

        <M_t rho, a>
            =
        <rho, M_t^* a>.

    Parameters
    ----------
    a : ndarray
        Field of shape (Nt, ...).

    Returns
    -------
    adj : ndarray
        Field of shape (Nt + 1, ...).
    """

    a = np.asarray(a, dtype=float)

    Nt = a.shape[0]

    if Nt < 1:
        raise ValueError(
            "a must contain at least one time interval."
        )

    adj = np.zeros(
        (Nt + 1,) + a.shape[1:],
        dtype=float,
    )

    adj[0] = 0.5 * a[0]
    adj[-1] = 0.5 * a[-1]

    if Nt > 1:
        adj[1:-1] = 0.5 * (
            a[:-1] + a[1:]
        )

    return adj


def interpolate_cell_to_faces(u):
    """
    Interpolate a cell-centered scalar field onto interior faces.

    For direction r,

        (I_h u)_{j+1/2 e_r}
            =
        0.5 * (u_j + u_{j+e_r}).

    Parameters
    ----------
    u : ndarray
        Cell-centered scalar field of shape
        (N1, ..., ND).

    Returns
    -------
    faces : list of ndarray
        faces[r] contains the interpolated values
        on interior faces normal to direction r.
    """

    u = np.asarray(u, dtype=float)

    faces = []

    for axis in range(u.ndim):

        left = [slice(None)] * u.ndim
        right = [slice(None)] * u.ndim

        left[axis] = slice(
            0,
            u.shape[axis] - 1,
        )

        right[axis] = slice(
            1,
            u.shape[axis],
        )

        face_values = 0.5 * (
            u[tuple(left)]
            +
            u[tuple(right)]
        )

        faces.append(face_values)

    return faces


def interpolate_faces_to_cells_adjoint(
    faces,
    cell_shape,
):
    """
    Euclidean adjoint of the cell-to-face interpolation.

    It satisfies

        sum_r <I_{h,r} u, f_r>
        =
        <u, I_h^* f>.

    Parameters
    ----------
    faces : list of ndarray
        Face-centered scalar arrays.

    cell_shape : tuple
        Shape of the cell-centered grid.

    Returns
    -------
    adj : ndarray
        Cell-centered adjoint field.
    """

    ndim = len(cell_shape)

    if len(faces) != ndim:
        raise ValueError(
            "The number of face arrays must equal "
            "the spatial dimension."
        )

    adj = np.zeros(
        cell_shape,
        dtype=float,
    )

    for axis in range(ndim):

        f = np.asarray(
            faces[axis],
            dtype=float,
        )

        expected_shape = list(cell_shape)
        expected_shape[axis] -= 1
        expected_shape = tuple(expected_shape)

        if f.shape != expected_shape:
            raise ValueError(
                f"Face component {axis} has shape "
                f"{f.shape}, but expected "
                f"{expected_shape}."
            )

        left = [slice(None)] * ndim
        right = [slice(None)] * ndim

        left[axis] = slice(
            0,
            cell_shape[axis] - 1,
        )

        right[axis] = slice(
            1,
            cell_shape[axis],
        )

        adj[tuple(left)] += 0.5 * f
        adj[tuple(right)] += 0.5 * f

    return adj

# ============================================================
# FACE-CENTERED MOMENTUM -> CELL-CENTERED MOMENTUM
# ============================================================


def center_momentum_to_cells(
    momentum,
    cell_shape,
):
    """
    Collocate the six staggered momentum components at cell
    centers.

    Parameters
    ----------
    momentum : sequence of length 6
        momentum[axis] has shape

            (Nt,) + face_shape_axis,

        where face_shape_axis is `cell_shape` with one fewer
        entry in the corresponding spatial direction.

    cell_shape : tuple
        Six-dimensional spatial cell shape.

    Returns
    -------
    momentum_cells : ndarray
        Cell-centered momentum with shape

            (Nt,) + cell_shape + (6,).

        The final axis stores the six momentum components.

    Notes
    -----
    For each component, an interior cell receives one half of
    each adjacent interior face value.

    Exterior boundary faces are understood to carry zero flux.
    Thus boundary cells receive one half of the single adjacent
    interior face.

    This convention is linear and has a simple exact Euclidean
    adjoint.
    """

    if len(
        cell_shape
    ) != 6:
        raise ValueError(
            "cell_shape must have length 6."
        )

    if len(
        momentum
    ) != 6:
        raise ValueError(
            "momentum must contain six face-centered components."
        )

    momentum = [
        np.asarray(
            component,
            dtype=float,
        )
        for component in momentum
    ]

    Nt = (
        momentum[0].shape[0]
    )

    result = np.zeros(
        (
            Nt,
        )
        + tuple(
            cell_shape
        )
        + (
            6,
        ),
        dtype=float,
    )

    for axis in range(
        6
    ):

        component = (
            momentum[
                axis
            ]
        )

        expected_face_shape = list(
            cell_shape
        )

        expected_face_shape[
            axis
        ] -= 1

        expected_shape = (
            Nt,
        ) + tuple(
            expected_face_shape
        )

        if component.shape != expected_shape:
            raise ValueError(
                f"Momentum component {axis} has shape "
                f"{component.shape}, but expected "
                f"{expected_shape}."
            )

        left_cells = [
            slice(None)
        ] * 6

        right_cells = [
            slice(None)
        ] * 6

        left_cells[
            axis
        ] = slice(
            0,
            cell_shape[
                axis
            ]
            - 1,
        )

        right_cells[
            axis
        ] = slice(
            1,
            cell_shape[
                axis
            ],
        )

        left_index = (
            slice(None),
        ) + tuple(
            left_cells
        ) + (
            axis,
        )

        right_index = (
            slice(None),
        ) + tuple(
            right_cells
        ) + (
            axis,
        )

        result[
            left_index
        ] += (
            0.5
            * component
        )

        result[
            right_index
        ] += (
            0.5
            * component
        )

    return result


# ============================================================
# ADJOINT OF MOMENTUM COLLOCATION
# ============================================================


def center_momentum_adjoint(
    cell_vector,
):
    """
    Euclidean adjoint of `center_momentum_to_cells`.

    If

        C_h m

    denotes the cell-centered six-component vector field
    produced by `center_momentum_to_cells`, this function
    returns

        C_h^* z

    and satisfies

        <C_h m, z>
        =
        <m, C_h^* z>.

    Parameters
    ----------
    cell_vector : ndarray
        Cell-centered vector field with shape

            (Nt,) + cell_shape + (6,).

    Returns
    -------
    momentum_faces : list of ndarray
        Six face-centered scalar components.
    """

    cell_vector = np.asarray(
        cell_vector,
        dtype=float,
    )

    if cell_vector.ndim != 8:
        raise ValueError(
            "cell_vector must have shape "
            "(Nt,) + six spatial dimensions + (6,)."
        )

    if cell_vector.shape[-1] != 6:
        raise ValueError(
            "The final axis of cell_vector must have length 6."
        )

    Nt = (
        cell_vector.shape[0]
    )

    cell_shape = (
        cell_vector.shape[
            1:-1
        ]
    )

    if len(
        cell_shape
    ) != 6:
        raise ValueError(
            "cell_vector must live on a six-dimensional "
            "spatial grid."
        )

    faces = []

    for axis in range(
        6
    ):

        face_shape = list(
            cell_shape
        )

        face_shape[
            axis
        ] -= 1

        component = np.zeros(
            (
                Nt,
            )
            + tuple(
                face_shape
            ),
            dtype=float,
        )

        left_cells = [
            slice(None)
        ] * 6

        right_cells = [
            slice(None)
        ] * 6

        left_cells[
            axis
        ] = slice(
            0,
            cell_shape[
                axis
            ]
            - 1,
        )

        right_cells[
            axis
        ] = slice(
            1,
            cell_shape[
                axis
            ],
        )

        left_index = (
            slice(None),
        ) + tuple(
            left_cells
        ) + (
            axis,
        )

        right_index = (
            slice(None),
        ) + tuple(
            right_cells
        ) + (
            axis,
        )

        component += (
            0.5
            * cell_vector[
                left_index
            ]
        )

        component += (
            0.5
            * cell_vector[
                right_index
            ]
        )

        faces.append(
            component
        )

    return faces


# ============================================================
# SPLIT / JOIN THREE 2D BLOCKS
# ============================================================


def split_three_momentum_blocks(
    momentum_cells,
):
    """
    Split a cell-centered six-component momentum field into
    three R^2-valued marginal blocks.

    Parameters
    ----------
    momentum_cells : ndarray
        Shape

            (...) + (6,).

    Returns
    -------
    m1, m2, m3 : ndarray
        Each has shape

            (...) + (2,).
    """

    momentum_cells = np.asarray(
        momentum_cells,
        dtype=float,
    )

    if momentum_cells.shape[-1] != 6:
        raise ValueError(
            "The final axis must have length 6."
        )

    return (
        momentum_cells[
            ...,
            0:2,
        ],
        momentum_cells[
            ...,
            2:4,
        ],
        momentum_cells[
            ...,
            4:6,
        ],
    )


def join_three_momentum_blocks(
    m1,
    m2,
    m3,
):
    """
    Join three R^2-valued blocks into one six-component field.

    Parameters
    ----------
    m1, m2, m3 : ndarray
        Identical shape

            (...) + (2,).

    Returns
    -------
    momentum_cells : ndarray
        Shape

            (...) + (6,).
    """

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

    if m1.shape != m2.shape:
        raise ValueError(
            "m1 and m2 must have the same shape."
        )

    if m1.shape != m3.shape:
        raise ValueError(
            "m1 and m3 must have the same shape."
        )

    if m1.shape[-1] != 2:
        raise ValueError(
            "The final axis of each block must have length 2."
        )

    return np.concatenate(
        (
            m1,
            m2,
            m3,
        ),
        axis=-1,
    )