import numpy as np

from invariant_mmot.averaging_operators import (
    center_momentum_to_cells,
    split_three_momentum_blocks,
    time_average,
)
from invariant_mmot.barycentric_action import (
    barycentric_action,
    barycentric_momentum_numerator,
)


def make_face_momentum(nt, cell_shape, rng):
    momentum = []

    for axis in range(6):
        face_shape = list(cell_shape)
        face_shape[axis] -= 1
        momentum.append(
            rng.standard_normal((nt,) + tuple(face_shape))
        )

    return momentum


def manual_collocation(momentum, cell_shape):
    """Independent cell-by-cell reconstruction with zero exterior faces."""
    nt = momentum[0].shape[0]
    result = np.zeros((nt,) + cell_shape + (6,))

    for k in range(nt):
        for cell in np.ndindex(cell_shape):
            for axis in range(6):
                value = 0.0

                if cell[axis] > 0:
                    left_face = list(cell)
                    left_face[axis] -= 1
                    value += momentum[axis][
                        (k,) + tuple(left_face)
                    ]

                if cell[axis] < cell_shape[axis] - 1:
                    value += momentum[axis][(k,) + cell]

                result[(k,) + cell + (axis,)] = 0.5 * value

    return result


def manual_moving_blocks(cell_vector, time, theta2, theta3):
    """Apply inverse rotations explicitly, without geometry helpers."""
    blocks = []

    for i, theta in enumerate((0.0, theta2, theta3)):
        x = cell_vector[..., 2 * i]
        y = cell_vector[..., 2 * i + 1]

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

    return blocks


def manual_pairwise_numerator(blocks):
    """N = (|hat z1-hat z2|² + |hat z1-hat z3|²
             + |hat z2-hat z3|²) / 9."""
    z1, z2, z3 = blocks

    return (
        np.sum((z1 - z2) ** 2, axis=-1)
        + np.sum((z1 - z3) ** 2, axis=-1)
        + np.sum((z2 - z3) ** 2, axis=-1)
    ) / 9.0


def test_collocated_numerator_matches_independent_reference():
    rng = np.random.default_rng(2601)
    cell_shape = (3, 4, 3, 3, 3, 3)
    nt = 2
    theta2, theta3 = 0.8, -0.55
    times = (np.arange(nt) + 0.5) / nt

    momentum = make_face_momentum(nt, cell_shape, rng)

    centered = center_momentum_to_cells(momentum, cell_shape)
    reference = manual_collocation(momentum, cell_shape)

    np.testing.assert_allclose(
        centered, reference, rtol=1e-13, atol=1e-13
    )

    blocks = split_three_momentum_blocks(centered)

    for k, time in enumerate(times):
        actual = barycentric_momentum_numerator(
            blocks[0][k],
            blocks[1][k],
            blocks[2][k],
            time=time,
            theta2=theta2,
            theta3=theta3,
        )

        expected = manual_pairwise_numerator(
            manual_moving_blocks(
                reference[k], time, theta2, theta3
            )
        )

        np.testing.assert_allclose(
            actual, expected, rtol=1e-12, atol=1e-12
        )


def test_space_time_action_matches_independent_reference():
    rng = np.random.default_rng(2602)
    cell_shape = (3,) * 6
    nt = 3
    dt = 1.0 / nt
    h = 0.4
    theta2, theta3 = 0.9, -0.7
    times = (np.arange(nt) + 0.5) * dt

    # Strictly positive synthetic density isolates composition
    # from the separately tested zero-density convention.
    rho = 0.5 + rng.random((nt + 1,) + cell_shape)
    momentum = make_face_momentum(nt, cell_shape, rng)

    rho_mid = time_average(rho)
    centered = center_momentum_to_cells(momentum, cell_shape)
    blocks = split_three_momentum_blocks(centered)

    actual = barycentric_action(
        rho=rho_mid,
        m1=blocks[0],
        m2=blocks[1],
        m3=blocks[2],
        times=times,
        dt=dt,
        cell_volume=h**6,
        theta2=theta2,
        theta3=theta3,
    )

    reference = manual_collocation(momentum, cell_shape)
    expected = 0.0

    for k, time in enumerate(times):
        numerator = manual_pairwise_numerator(
            manual_moving_blocks(
                reference[k], time, theta2, theta3
            )
        )

        density = 0.5 * (rho[k] + rho[k + 1])
        expected += np.sum(numerator / density)

    expected *= dt * h**6

    np.testing.assert_allclose(
        actual, expected, rtol=1e-12, atol=1e-12
    )


def test_staggered_action_momentum_directional_derivative():
    from invariant_mmot.averaging_operators import (
        center_momentum_adjoint,
    )

    rng = np.random.default_rng(2603)
    cell_shape = (3, 4, 3, 3, 3, 3)
    nt = 3
    dt = 1.0 / nt
    h = 0.4
    theta2, theta3 = 0.85, -0.65
    times = (np.arange(nt) + 0.5) * dt

    # Density is fixed and strictly positive for this test.
    rho_mid = 0.5 + rng.random((nt,) + cell_shape)

    momentum = make_face_momentum(nt, cell_shape, rng)
    direction = make_face_momentum(nt, cell_shape, rng)

    def energy(face_momentum):
        centered = center_momentum_to_cells(
            face_momentum, cell_shape
        )
        blocks = split_three_momentum_blocks(centered)

        return barycentric_action(
            rho=rho_mid,
            m1=blocks[0],
            m2=blocks[1],
            m3=blocks[2],
            times=times,
            dt=dt,
            cell_volume=h**6,
            theta2=theta2,
            theta3=theta3,
        )

    centered = center_momentum_to_cells(
        momentum, cell_shape
    )
    cell_gradient = np.zeros_like(centered)

    for k, time in enumerate(times):
        moving_blocks = manual_moving_blocks(
            centered[k], time, theta2, theta3
        )
        moving_mean = sum(moving_blocks) / 3.0

        for i, theta in enumerate((0.0, theta2, theta3)):
            relative = moving_blocks[i] - moving_mean
            moving_gradient = (
                (2.0 / 3.0)
                * relative
                / rho_mid[k][..., None]
            )

            # Return the gradient to the laboratory frame:
            # Q_i = R(time * theta_i).
            cosine = np.cos(time * theta)
            sine = np.sin(time * theta)
            gx = moving_gradient[..., 0]
            gy = moving_gradient[..., 1]

            cell_gradient[k, ..., 2 * i] = (
                cosine * gx - sine * gy
            )
            cell_gradient[k, ..., 2 * i + 1] = (
                sine * gx + cosine * gy
            )

    face_gradient = center_momentum_adjoint(cell_gradient)

    predicted = dt * h**6 * sum(
        np.sum(gradient * perturbation)
        for gradient, perturbation in zip(
            face_gradient, direction
        )
    )

    # Avoid a vacuous check with an almost-zero derivative.
    assert abs(predicted) > 1e-6

    for epsilon in (1e-3, 1e-4):
        plus = [
            component + epsilon * perturbation
            for component, perturbation in zip(
                momentum, direction
            )
        ]
        minus = [
            component - epsilon * perturbation
            for component, perturbation in zip(
                momentum, direction
            )
        ]

        measured = (
            energy(plus) - energy(minus)
        ) / (2.0 * epsilon)

        np.testing.assert_allclose(
            measured,
            predicted,
            rtol=1e-7,
            atol=1e-9,
        )