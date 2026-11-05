import numpy as np
import pytest

from invariant_mmot.averaging_operators import (
    time_average,
    time_average_adjoint,
    interpolate_cell_to_faces,
    interpolate_faces_to_cells_adjoint,
    center_momentum_to_cells,
    center_momentum_adjoint,
    split_three_momentum_blocks,
    join_three_momentum_blocks,
)


def test_time_average_values():
    rho = np.array(
        [
            [0.0, 2.0],
            [2.0, 4.0],
            [6.0, 8.0],
        ]
    )

    result = time_average(
        rho
    )

    expected = np.array(
        [
            [1.0, 3.0],
            [4.0, 6.0],
        ]
    )

    assert np.allclose(
        result,
        expected,
    )


def test_time_average_adjoint_identity():
    rng = np.random.default_rng(
        123
    )

    Nt = 4
    spatial_shape = (
        3,
        2,
    )

    rho = rng.standard_normal(
        (
            Nt + 1,
        )
        + spatial_shape
    )

    a = rng.standard_normal(
        (
            Nt,
        )
        + spatial_shape
    )

    lhs = np.sum(
        time_average(
            rho
        )
        * a
    )

    rhs = np.sum(
        rho
        * time_average_adjoint(
            a
        )
    )

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-12,
        atol=1e-12,
    )


def test_interpolation_shapes():
    u = np.zeros(
        (
            4,
            5,
            3,
        )
    )

    faces = interpolate_cell_to_faces(
        u
    )

    assert len(
        faces
    ) == 3

    assert faces[0].shape == (
        3,
        5,
        3,
    )

    assert faces[1].shape == (
        4,
        4,
        3,
    )

    assert faces[2].shape == (
        4,
        5,
        2,
    )


def test_interpolation_values():
    u = np.array(
        [
            0.0,
            2.0,
            6.0,
            8.0,
        ]
    )

    result = (
        interpolate_cell_to_faces(
            u
        )[0]
    )

    expected = np.array(
        [
            1.0,
            4.0,
            7.0,
        ]
    )

    assert np.allclose(
        result,
        expected,
    )


def test_spatial_interpolation_adjoint_identity():
    rng = np.random.default_rng(
        456
    )

    cell_shape = (
        4,
        3,
        5,
    )

    u = rng.standard_normal(
        cell_shape
    )

    Iu = interpolate_cell_to_faces(
        u
    )

    faces = [
        rng.standard_normal(
            v.shape
        )
        for v in Iu
    ]

    lhs = sum(
        np.sum(
            v * f
        )
        for v, f in zip(
            Iu,
            faces,
        )
    )

    rhs = np.sum(
        u
        * interpolate_faces_to_cells_adjoint(
            faces,
            cell_shape,
        )
    )

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-12,
        atol=1e-12,
    )


# ============================================================
# MOMENTUM COLLOCATION
# ============================================================


def make_random_face_momentum(
    Nt,
    cell_shape,
    rng,
):
    momentum = []

    for axis in range(
        6
    ):

        face_shape = list(
            cell_shape
        )

        face_shape[
            axis
        ] -= 1

        momentum.append(
            rng.standard_normal(
                (
                    Nt,
                )
                + tuple(
                    face_shape
                )
            )
        )

    return momentum


def test_center_momentum_shape():
    rng = np.random.default_rng(
        10
    )

    Nt = 2

    cell_shape = (
        3,
        3,
        3,
        3,
        3,
        3,
    )

    momentum = (
        make_random_face_momentum(
            Nt,
            cell_shape,
            rng,
        )
    )

    result = (
        center_momentum_to_cells(
            momentum,
            cell_shape,
        )
    )

    assert result.shape == (
        Nt,
    ) + cell_shape + (
        6,
    )


def test_center_momentum_constant_interior_faces():
    """
    A constant interior face field gives the same constant in
    cells having two adjacent faces, while boundary cells get
    one half because the exterior no-flux face is zero.
    """

    Nt = 1

    cell_shape = (
        4,
        3,
        3,
        3,
        3,
        3,
    )

    momentum = []

    for axis in range(
        6
    ):

        face_shape = list(
            cell_shape
        )

        face_shape[
            axis
        ] -= 1

        momentum.append(
            np.zeros(
                (
                    Nt,
                )
                + tuple(
                    face_shape
                ),
                dtype=float,
            )
        )

    momentum[0][...] = 2.0

    centered = (
        center_momentum_to_cells(
            momentum,
            cell_shape,
        )
    )

    assert np.allclose(
        centered[
            0,
            1:-1,
            ...,
            0,
        ],
        2.0,
    )

    assert np.allclose(
        centered[
            0,
            0,
            ...,
            0,
        ],
        1.0,
    )

    assert np.allclose(
        centered[
            0,
            -1,
            ...,
            0,
        ],
        1.0,
    )


def test_center_momentum_adjoint_identity():
    """
    Verify exactly

        <C_h m, z>
        =
        <m, C_h^* z>.
    """

    rng = np.random.default_rng(
        20261026
    )

    Nt = 2

    cell_shape = (
        3,
        4,
        3,
        3,
        3,
        3,
    )

    momentum = (
        make_random_face_momentum(
            Nt,
            cell_shape,
            rng,
        )
    )

    centered = (
        center_momentum_to_cells(
            momentum,
            cell_shape,
        )
    )

    z = rng.standard_normal(
        centered.shape
    )

    lhs = np.sum(
        centered
        * z
    )

    adjoint = (
        center_momentum_adjoint(
            z
        )
    )

    rhs = sum(
        np.sum(
            momentum[axis]
            * adjoint[axis]
        )
        for axis in range(
            6
        )
    )

    assert np.allclose(
        lhs,
        rhs,
        rtol=1e-12,
        atol=1e-12,
    )


def test_center_momentum_adjoint_shapes():
    Nt = 2

    cell_shape = (
        3,
        4,
        3,
        5,
        3,
        4,
    )

    z = np.zeros(
        (
            Nt,
        )
        + cell_shape
        + (
            6,
        )
    )

    faces = (
        center_momentum_adjoint(
            z
        )
    )

    assert len(
        faces
    ) == 6

    for axis in range(
        6
    ):

        expected_shape = list(
            cell_shape
        )

        expected_shape[
            axis
        ] -= 1

        assert faces[
            axis
        ].shape == (
            Nt,
        ) + tuple(
            expected_shape
        )


# ============================================================
# THREE MARGINAL BLOCKS
# ============================================================


def test_split_three_momentum_blocks():
    rng = np.random.default_rng(
        77
    )

    momentum = rng.standard_normal(
        (
            2,
            3,
            4,
            6,
        )
    )

    (
        m1,
        m2,
        m3,
    ) = split_three_momentum_blocks(
        momentum
    )

    assert m1.shape == (
        2,
        3,
        4,
        2,
    )

    assert m2.shape == (
        2,
        3,
        4,
        2,
    )

    assert m3.shape == (
        2,
        3,
        4,
        2,
    )

    assert np.allclose(
        m1,
        momentum[
            ...,
            0:2,
        ],
    )

    assert np.allclose(
        m2,
        momentum[
            ...,
            2:4,
        ],
    )

    assert np.allclose(
        m3,
        momentum[
            ...,
            4:6,
        ],
    )


def test_join_three_momentum_blocks():
    rng = np.random.default_rng(
        88
    )

    shape = (
        2,
        3,
        4,
        2,
    )

    m1 = rng.standard_normal(
        shape
    )

    m2 = rng.standard_normal(
        shape
    )

    m3 = rng.standard_normal(
        shape
    )

    result = (
        join_three_momentum_blocks(
            m1,
            m2,
            m3,
        )
    )

    assert result.shape == (
        2,
        3,
        4,
        6,
    )

    assert np.allclose(
        result[
            ...,
            0:2,
        ],
        m1,
    )

    assert np.allclose(
        result[
            ...,
            2:4,
        ],
        m2,
    )

    assert np.allclose(
        result[
            ...,
            4:6,
        ],
        m3,
    )


def test_split_then_join_recovers_field():
    rng = np.random.default_rng(
        99
    )

    momentum = rng.standard_normal(
        (
            2,
            3,
            4,
            5,
            6,
        )
    )

    blocks = (
        split_three_momentum_blocks(
            momentum
        )
    )

    reconstructed = (
        join_three_momentum_blocks(
            *blocks
        )
    )

    assert np.allclose(
        reconstructed,
        momentum,
        atol=1e-12,
    )


# ============================================================
# VALIDATION
# ============================================================


def test_center_momentum_rejects_wrong_number_of_components():
    cell_shape = (
        3,
        3,
        3,
        3,
        3,
        3,
    )

    momentum = [
        np.zeros(
            (
                1,
                2,
                3,
                3,
                3,
                3,
                3,
            )
        )
        for _ in range(
            5
        )
    ]

    with pytest.raises(
        ValueError
    ):
        center_momentum_to_cells(
            momentum,
            cell_shape,
        )


def test_split_rejects_wrong_final_dimension():
    values = np.zeros(
        (
            3,
            5,
        )
    )

    with pytest.raises(
        ValueError
    ):
        split_three_momentum_blocks(
            values
        )


def test_join_rejects_mismatched_shapes():
    m1 = np.zeros(
        (
            4,
            2,
        )
    )

    m2 = np.zeros(
        (
            5,
            2,
        )
    )

    m3 = np.zeros(
        (
            4,
            2,
        )
    )

    with pytest.raises(
        ValueError
    ):
        join_three_momentum_blocks(
            m1,
            m2,
            m3,
        )